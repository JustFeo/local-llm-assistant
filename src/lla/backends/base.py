from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterable, List, Optional


class InferenceBackend(ABC):
    """Abstract base for all inference backends."""

    @abstractmethod
    def load_model(self, model_path: str, **kwargs: Any) -> None:
        raise NotImplementedError

    @abstractmethod
    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        stream: bool = False,
        temperature: float = 0.7,
        **kwargs: Any,
    ) -> Iterable[str] | str:
        raise NotImplementedError

    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError

    def shutdown(self) -> None:
        return None


def get_backend_class(name: str):
    name = (name or "").lower()
    if name in {"mock", "test", "ci"}:
        from .mock_backend import MockBackend

        return MockBackend
    if name in {"transformers", "hf", "huggingface"}:
        from .transformers_backend import TransformersBackend

        return TransformersBackend
    if name in {"ggml", "llamacpp", "llama.cpp"}:
        from .ggml_backend import GGMLBackend

        return GGMLBackend
    if name in {"vllm"}:
        # optional in future
        try:
            from .transformers_backend import TransformersBackend  # placeholder

            return TransformersBackend
        except Exception as exc:
            raise RuntimeError("vLLM backend not implemented in this lightweight repo") from exc
    raise ValueError(f"Unknown backend: {name}") 