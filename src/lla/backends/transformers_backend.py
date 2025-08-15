from __future__ import annotations

from typing import Iterable, List, Optional

from .base import InferenceBackend


class TransformersBackend(InferenceBackend):
    def __init__(self) -> None:
        self.model = None
        self.tokenizer = None
        self.pipeline = None

    def load_model(self, model_path: str, **kwargs) -> None:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
        except Exception as exc:  # pragma: no cover - only when missing deps
            raise RuntimeError(
                "transformers not installed. Install extras: pip install '.[transformers]'"
            ) from exc
        model_id = model_path or "mistralai/Mistral-7B-v0.1"
        device = kwargs.get("device", 0)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id)
        self.pipeline = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            device=device,
        )

    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        stream: bool = False,
        temperature: float = 0.7,
        **kwargs,
    ) -> Iterable[str] | str:
        if self.pipeline is None:
            raise RuntimeError("Model not loaded")
        outputs = self.pipeline(
            prompt,
            max_new_tokens=max_tokens,
            do_sample=temperature > 0,
            temperature=temperature,
            return_full_text=False,
        )
        text = outputs[0]["generated_text"]
        if stream:
            for ch in text:
                yield ch
        return text

    def embed(self, texts: List[str]) -> List[List[float]]:
        # try sentence-transformers if available; else naive fallback
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            vecs = model.encode(texts, normalize_embeddings=True)
            return [v.tolist() for v in vecs]
        except Exception:
            # simple bag-of-words fallback (same as mock)
            from .mock_backend import MockBackend

            return MockBackend().embed(texts) 