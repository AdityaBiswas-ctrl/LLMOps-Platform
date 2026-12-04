"""Entrypoint: `uvicorn src.server.main:app`. Configure with env vars (see README)."""
import os

from src.config import load_params
from src.server.app import create_app
from src.server.backends import HFBackend, HostedBackend, MockBackend
from src.server.ratelimit import TokenBucketLimiter

cfg = load_params()
mode = os.environ.get("BACKEND", "finetuned")  # finetuned | base | mock
if mode == "mock":
    primary = MockBackend()
elif mode == "base":
    primary = HFBackend(cfg["model"]["base"])
else:
    primary = HFBackend(cfg["model"]["base"], os.environ.get("ADAPTER_DIR", cfg["model"]["adapter_dir"]))

fallback = HostedBackend() if os.environ.get("ANTHROPIC_API_KEY") else None
limiter = TokenBucketLimiter(cfg["serve"]["rate_limit_per_min"], cfg["serve"]["burst"])
app = create_app(primary, fallback, limiter)
