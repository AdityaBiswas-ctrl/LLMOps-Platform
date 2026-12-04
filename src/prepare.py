"""DVC stage 1: download the dataset and write train/test JSONL files."""
import json
import random

from datasets import load_dataset

from src.config import ROOT, load_params


def main():
    p = load_params()["data"]
    ds = load_dataset(p["dataset"], split="train")
    rows = [
        {"instruction": r["instruction"], "response": r["response"]}
        for r in ds
        if r["category"] == p["category"]
    ][: p["max_samples"]]
    random.Random(p["seed"]).shuffle(rows)
    n_test = max(1, int(len(rows) * p["test_size"]))
    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("test", rows[:n_test]), ("train", rows[n_test:])):
        with open(out / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in part)
    print(f"train={len(rows) - n_test} test={n_test}")


if __name__ == "__main__":
    main()
