from src.benchmark import run, to_markdown
from src.common import build_rag_prompt, token_f1
from src.rag import Retriever
from src.server.backends import MockBackend


def test_token_f1_bounds():
    assert token_f1("the cat sat", "the cat sat") == 1.0
    assert token_f1("dog", "cat") == 0.0
    assert 0 < token_f1("the cat", "the cat sat down") < 1


def test_retriever_finds_similar_question():
    r = Retriever(["how to bake bread", "capital of france"], ["use an oven", "paris"])
    assert r.top_k("what is the capital city of france", 1) == ["paris"]


def test_rag_prompt_contains_refs():
    assert "paris" in build_rag_prompt("capital?", ["paris"])


def test_benchmark_runs_end_to_end_with_mock_backends():
    cfg = {"benchmark": {"n_prompts": 3, "gpu_cost_per_hour": 1.0, "rag_top_k": 1},
           "serve": {"max_new_tokens": 16}}
    train = [{"instruction": "capital of france", "response": "paris"}]
    test = [{"instruction": f"question {i}", "response": "answer"} for i in range(5)]
    res = run(MockBackend(), MockBackend(), train, test, cfg)
    assert set(res) == {"base", "finetuned", "base_rag"}
    assert res["base"]["n_prompts"] == 3
    assert "token F1" in to_markdown(res)
