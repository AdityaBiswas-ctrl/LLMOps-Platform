"""FastAPI gateway: streaming + non-streaming generation, rate limiting, fallback and Prometheus metrics."""
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from src.server.backends import Backend
from src.server.ratelimit import TokenBucketLimiter


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    max_new_tokens: int = Field(default=128, ge=1, le=512)
    stream: bool = False


def create_app(primary: Backend, fallback: Backend | None = None,
               limiter: TokenBucketLimiter | None = None) -> FastAPI:
    app = FastAPI(title="LLMOps Gateway")
    reg = CollectorRegistry()  # per-app registry keeps tests isolated
    requests_total = Counter("llm_requests_total", "Requests", ["backend", "status"], registry=reg)
    latency = Histogram("llm_request_latency_seconds", "End-to-end latency", ["backend"], registry=reg)
    tokens_total = Counter("llm_output_words_total", "Approx. output words", ["backend"], registry=reg)
    rate_limited = Counter("llm_rate_limited_total", "Rejected by rate limiter", registry=reg)
    fallbacks = Counter("llm_fallback_total", "Fallbacks to hosted backend", registry=reg)
    in_flight = Gauge("llm_in_flight_requests", "Requests being served", registry=reg)

    def client_key(request: Request) -> str:
        return request.headers.get("x-api-key") or (request.client.host if request.client else "anon")

    def run_generate(req: GenerateRequest) -> tuple[str, str]:
        try:
            return primary.generate(req.prompt, req.max_new_tokens), primary.name
        except Exception:
            if fallback is None:
                raise
            fallbacks.inc()
            return fallback.generate(req.prompt, req.max_new_tokens), fallback.name

    def run_stream(req: GenerateRequest):
        backend, it = primary, None
        try:
            it = primary.stream(req.prompt, req.max_new_tokens)
            first = next(it)  # failures before the first token can still fall back
        except StopIteration:
            return backend, iter(())
        except Exception:
            if fallback is None:
                raise
            fallbacks.inc()
            backend = fallback
            return backend, fallback.stream(req.prompt, req.max_new_tokens)

        def chain():
            yield first
            yield from it
        return backend, chain()

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "backend": primary.name, "fallback": fallback.name if fallback else None}

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(reg), media_type=CONTENT_TYPE_LATEST)

    @app.post("/generate")
    def generate(req: GenerateRequest, request: Request):
        if limiter is not None:
            ok, retry = limiter.allow(client_key(request))
            if not ok:
                rate_limited.inc()
                return JSONResponse({"detail": "rate limit exceeded"}, status_code=429,
                                    headers={"Retry-After": str(int(retry) + 1)})
        start = time.perf_counter()
        in_flight.inc()
        try:
            if req.stream:
                backend, it = run_stream(req)

                def body():
                    try:
                        for piece in it:
                            tokens_total.labels(backend.name).inc(len(piece.split()))
                            yield piece
                    finally:
                        latency.labels(backend.name).observe(time.perf_counter() - start)
                        in_flight.dec()
                requests_total.labels(backend.name, "ok").inc()
                return StreamingResponse(body(), media_type="text/event-stream")
            text, used = run_generate(req)
            latency.labels(used).observe(time.perf_counter() - start)
            tokens_total.labels(used).inc(len(text.split()))
            requests_total.labels(used, "ok").inc()
            in_flight.dec()
            return {"backend": used, "output": text}
        except Exception as exc:
            requests_total.labels(primary.name, "error").inc()
            in_flight.dec()
            return JSONResponse({"detail": f"generation failed: {exc}"}, status_code=502)

    return app
