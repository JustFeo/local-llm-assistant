from __future__ import annotations

from typing import Iterable, List

from .base import InferenceBackend


class GGMLBackend(InferenceBackend):
    def __init__(self) -> None:
        self.llm = None

    def load_model(self, model_path: str, **kwargs) -> None:
        try:
            from llama_cpp import Llama
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "llama-cpp-python not installed. Install extras: pip install '.[llamacpp]'"
            ) from exc
        model_file = model_path
        if not model_file:
            raise RuntimeError("Please set model_path to your ggml/gguf file")
        self.llm = Llama(model_path=model_file, n_ctx=kwargs.get("n_ctx", 4096))

    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        stream: bool = False,
        temperature: float = 0.7,
        **kwargs,
    ) -> Iterable[str] | str:
        if self.llm is None:
            raise RuntimeError("Model not loaded")
        if stream:
            for out in self.llm(
                prompt, max_tokens=max_tokens, temperature=temperature, stream=True
            ):
                yield out["choices"][0]["text"]
        else:
            out = self.llm(prompt, max_tokens=max_tokens, temperature=temperature)
            return out["choices"][0]["text"]

    def embed(self, texts: List[str]) -> List[List[float]]:
        # llama.cpp supports embeddings with gguf models that include them
        if self.llm is None:
            raise RuntimeError("Model not loaded")
        try:
            embs = self.llm.embed(texts)
            return [e.tolist() if hasattr(e, "tolist") else list(e) for e in embs]
        except Exception:
            # fallback
            from .mock_backend import MockBackend

            return MockBackend().embed(texts) 