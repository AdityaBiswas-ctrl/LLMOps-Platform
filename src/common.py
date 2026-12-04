"""Prompt format and the scoring metric shared by training, serving and benchmarking."""
import re
from collections import Counter

TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n"
RAG_TEMPLATE = (
    "### Reference answers to similar questions:\n{refs}\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n"
)


def build_prompt(instruction: str) -> str:
    return TEMPLATE.format(instruction=instruction.strip())


def build_rag_prompt(instruction: str, refs: list[str]) -> str:
    joined = "\n".join(f"- {r.strip()}" for r in refs)
    return RAG_TEMPLATE.format(refs=joined, instruction=instruction.strip())


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def token_f1(prediction: str, reference: str) -> float:
    """Token-overlap F1 between a prediction and a reference answer (0..1)."""
    p, r = _tokens(prediction), _tokens(reference)
    if not p or not r:
        return 0.0
    overlap = sum((Counter(p) & Counter(r)).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(r)
    return 2 * precision * recall / (precision + recall)
