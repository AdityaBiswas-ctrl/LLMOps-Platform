"""DVC stage 3: compare base vs fine-tuned vs base+RAG on the same held-out prompts.

Writes results/benchmark.json and results/benchmark.md. Cost per 1K requests is computed from
measured wall-clock time and the GPU price you set in params.yaml (benchmark.gpu_cost_per_hour).
"""
import json
import statistics
import time

from src.common import build_prompt, build_rag_prompt, token_f1
from src.config import ROOT, load_params
from src.rag import Retriever
from src.server.backends import Backend, HFBackend


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def evaluate(backend: Backend, prompts: list[str], refs: list[str], max_new_tokens: int,
             gpu_cost_per_hour: float) -> dict:
    scores, latencies = [], []
    t0 = time.perf_counter()
    for prompt, ref in zip(prompts, refs):
        s = time.perf_counter()
        scores.append(token_f1(backend.generate(prompt, max_new_tokens), ref))
        latencies.append(time.perf_counter() - s)
    wall = time.perf_counter() - t0
    n = len(prompts)
    lat_sorted = sorted(latencies)
    return {
        "n_prompts": n,
        "token_f1": round(statistics.mean(scores), 4),
        "latency_p50_s": round(statistics.median(latencies), 3),
        "latency_p95_s": round(lat_sorted[min(n - 1, int(0.95 * n))], 3),
        "cost_per_1k_requests_usd": round(gpu_cost_per_hour * (wall / n) / 3600 * 1000, 4),
    }


def run(base: Backend, tuned: Backend, train: list[dict], test: list[dict], cfg: dict) -> dict:
    b = cfg["benchmark"]
    test = test[: b["n_prompts"]]
    questions = [r["instruction"] for r in test]
    refs = [r["response"] for r in test]
    retriever = Retriever([r["instruction"] for r in train], [r["response"] for r in train])
    plain = [build_prompt(q) for q in questions]
    rag = [build_rag_prompt(q, retriever.top_k(q, b["rag_top_k"])) for q in questions]
    mnt, price = cfg["serve"]["max_new_tokens"], b["gpu_cost_per_hour"]
    return {
        "base": evaluate(base, plain, refs, mnt, price),
        "finetuned": evaluate(tuned, plain, refs, mnt, price),
        "base_rag": evaluate(base, rag, refs, mnt, price),
    }


def to_markdown(results: dict) -> str:
    lines = ["| setup | token F1 | p50 latency (s) | p95 latency (s) | cost / 1K req (USD) |", "|---|---|---|---|---|"]
    for name, r in results.items():
        lines.append(f"| {name} | {r['token_f1']} | {r['latency_p50_s']} | {r['latency_p95_s']} | {r['cost_per_1k_requests_usd']} |")
    return "\n".join(lines) + "\n"


def main():
    cfg = load_params()
    proc = ROOT / "data" / "processed"
    train, test = load_jsonl(proc / "train.jsonl"), load_jsonl(proc / "test.jsonl")
    base = HFBackend(cfg["model"]["base"])
    tuned = HFBackend(cfg["model"]["base"], str(ROOT / cfg["model"]["adapter_dir"]))
    results = run(base, tuned, train, test, cfg)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(results, indent=2))
    (out / "benchmark.md").write_text(to_markdown(results))
    print(to_markdown(results))


if __name__ == "__main__":
    main()
