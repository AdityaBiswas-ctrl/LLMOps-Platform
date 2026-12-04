"""Model backends: local HF model (+optional LoRA adapter), hosted API fallback, and a mock for tests."""
import os
import threading
from typing import Iterator


class Backend:
    name = "base"

    def generate(self, prompt: str, max_new_tokens: int) -> str:
        raise NotImplementedError

    def stream(self, prompt: str, max_new_tokens: int) -> Iterator[str]:
        yield self.generate(prompt, max_new_tokens)


class MockBackend(Backend):
    """Deterministic backend so the gateway can be tested without model weights."""
    name = "mock"

    def __init__(self, fail: bool = False):
        self.fail = fail

    def generate(self, prompt: str, max_new_tokens: int) -> str:
        if self.fail:
            raise RuntimeError("mock backend failure")
        return f"echo: {prompt.strip()[:60]}"

    def stream(self, prompt: str, max_new_tokens: int) -> Iterator[str]:
        if self.fail:
            raise RuntimeError("mock backend failure")
        for word in self.generate(prompt, max_new_tokens).split():
            yield word + " "


class HFBackend(Backend):
    """Local Hugging Face model. Pass adapter_dir to serve the LoRA fine-tuned version."""

    def __init__(self, base_model: str, adapter_dir: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = "finetuned" if adapter_dir else "base"
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(base_model)
        model = AutoModelForCausalLM.from_pretrained(base_model)
        if adapter_dir:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_dir)
        self.model = model.to(self.device).eval()

    def _inputs(self, prompt: str):
        return self.tok(prompt, return_tensors="pt").to(self.device)

    def generate(self, prompt: str, max_new_tokens: int) -> str:
        inputs = self._inputs(prompt)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def stream(self, prompt: str, max_new_tokens: int) -> Iterator[str]:
        from transformers import TextIteratorStreamer
        inputs = self._inputs(prompt)
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        kwargs = dict(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                      pad_token_id=self.tok.eos_token_id, streamer=streamer)
        threading.Thread(target=self.model.generate, kwargs=kwargs, daemon=True).start()
        yield from streamer


class HostedBackend(Backend):
    """Fallback to a hosted API (Anthropic Messages API) when the local model fails."""
    name = "hosted"

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or os.environ["ANTHROPIC_API_KEY"]
        self.model = model or os.environ.get("HOSTED_MODEL", "claude-haiku-5-5")

    def generate(self, prompt: str, max_new_tokens: int) -> str:
        import httpx
        resp = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
            json={"model": self.model, "max_tokens": max_new_tokens,
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=30,
        )
        resp.raise_for_status()
        return "".join(b.get("text", "") for b in resp.json()["content"])
