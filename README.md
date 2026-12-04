# LLMOps Platform: LoRA Fine-Tuning, Serving and Monitoring

An end-to-end pipeline that fine-tunes a small open-source LLM with LoRA, serves it behind a
production-style FastAPI gateway, and benchmarks it against the base model and a RAG setup.

```
 data (DVC) -> LoRA fine-tune (PEFT, MLflow) -> adapter -> FastAPI gateway -> Prometheus
                                                   |            |  streaming (SSE)
                                                   |            |  per-client rate limiting
                                                   |            |  fallback to hosted API
                                                   +-> benchmark: base vs fine-tuned vs base+RAG
```

## What is in the repo
| Path | Purpose |
|---|---|
| `src/prepare.py`, `src/train.py` | Dataset prep and LoRA training, runs tracked in MLflow |
| `dvc.yaml`, `params.yaml` | Reproducible pipeline: data, adapter and metrics are versioned with DVC |
| `src/server/` | Gateway: `/generate` (JSON or streaming), `/healthz`, `/metrics` |
| `src/benchmark.py`, `src/rag.py` | Compares base, fine-tuned and base+RAG on the same held-out prompts |
| `tests/` | 14 tests (rate limiter, streaming, fallback, metrics, benchmark harness) |
| `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` | Container, Prometheus and CI |

## Run it
```bash
pip install -r requirements-train.txt       # needs a machine with Hugging Face access (GPU recommended)
dvc init && dvc repro                       # prepare -> train -> benchmark
mlflow ui                                   # inspect training runs
BACKEND=finetuned uvicorn src.server.main:app --port 8000
curl -N localhost:8000/generate -H 'content-type: application/json' \
     -d '{"prompt":"What is photosynthesis?","stream":true}'
docker compose up                           # gateway + Prometheus on :9090
```
Try it without model weights: `BACKEND=mock uvicorn src.server.main:app`.
Tests: `pip install -r requirements-dev.txt && pytest`.

## Configuration
Everything is in `params.yaml`: base model, dataset, LoRA rank, learning rate, rate limits and the
benchmark settings. Set `benchmark.gpu_cost_per_hour` to your real GPU price so cost per request is accurate.
Set `ANTHROPIC_API_KEY` to enable automatic fallback to a hosted model when the local model fails.

## Results
Run `dvc repro`, then paste `results/benchmark.md` here (token F1, p50/p95 latency, cost per 1K requests
for base, fine-tuned and base+RAG). Numbers in this table should only come from your own run.

| setup | token F1 | p50 latency (s) | p95 latency (s) | cost / 1K req (USD) |
|---|---|---|---|---|
| base | _run benchmark_ | | | |
| finetuned | _run benchmark_ | | | |
| base_rag | _run benchmark_ | | | |

## Design notes
- **Loss only on the answer:** prompt tokens are masked with -100 so LoRA learns the response, not the template.
- **Rate limiting:** token bucket per API key (or IP), returns `429` with `Retry-After`.
- **Fallback:** if the local backend errors (including before the first streamed token), the request is
  retried on the hosted backend and counted in `llm_fallback_total`.
- **Monitoring:** request count, latency histogram, output words, rate-limit rejections, fallbacks and
  in-flight requests are exported at `/metrics`.
- **Metric:** token-overlap F1 is a cheap proxy for answer quality; swap in an LLM-as-judge for a stronger eval.
