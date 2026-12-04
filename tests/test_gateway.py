from fastapi.testclient import TestClient

from src.server.app import create_app
from src.server.backends import MockBackend
from src.server.ratelimit import TokenBucketLimiter


def client(primary=None, fallback=None, limiter=None):
    return TestClient(create_app(primary or MockBackend(), fallback, limiter))


def test_generate_returns_output():
    r = client().post("/generate", json={"prompt": "hello world"})
    assert r.status_code == 200
    assert r.json()["output"].startswith("echo: hello world")


def test_streaming_returns_all_chunks():
    r = client().post("/generate", json={"prompt": "hello world", "stream": True})
    assert r.status_code == 200
    assert r.text.strip() == "echo: hello world"


def test_rate_limit_rejects_after_burst():
    c = client(limiter=TokenBucketLimiter(per_minute=1, burst=2))
    codes = [c.post("/generate", json={"prompt": "hi"}).status_code for _ in range(4)]
    assert codes[:2] == [200, 200]
    assert 429 in codes[2:]


def test_rate_limit_is_per_client():
    c = client(limiter=TokenBucketLimiter(per_minute=1, burst=1))
    assert c.post("/generate", json={"prompt": "hi"}, headers={"x-api-key": "a"}).status_code == 200
    assert c.post("/generate", json={"prompt": "hi"}, headers={"x-api-key": "a"}).status_code == 429
    assert c.post("/generate", json={"prompt": "hi"}, headers={"x-api-key": "b"}).status_code == 200


def test_fallback_used_when_primary_fails():
    c = client(primary=MockBackend(fail=True), fallback=MockBackend())
    r = c.post("/generate", json={"prompt": "hi"})
    assert r.status_code == 200 and r.json()["output"].startswith("echo:")
    assert "llm_fallback_total 1.0" in c.get("/metrics").text


def test_fallback_used_for_streaming():
    c = client(primary=MockBackend(fail=True), fallback=MockBackend())
    r = c.post("/generate", json={"prompt": "hi there", "stream": True})
    assert r.status_code == 200 and "echo:" in r.text


def test_error_without_fallback_returns_502():
    r = client(primary=MockBackend(fail=True)).post("/generate", json={"prompt": "hi"})
    assert r.status_code == 502


def test_invalid_request_rejected():
    assert client().post("/generate", json={"prompt": ""}).status_code == 422


def test_metrics_exposed():
    c = client()
    c.post("/generate", json={"prompt": "hi"})
    text = c.get("/metrics").text
    assert "llm_requests_total" in text and "llm_request_latency_seconds" in text
    assert c.get("/healthz").json()["status"] == "ok"
