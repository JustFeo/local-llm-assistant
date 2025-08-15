from __future__ import annotations

import hashlib
import math
from typing import Iterable, List

from .base import InferenceBackend


class MockBackend(InferenceBackend):
    def __init__(self) -> None:
        self.model_path: str = "mock"

    def load_model(self, model_path: str, **kwargs) -> None:
        self.model_path = model_path or "mock"

    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        stream: bool = False,
        temperature: float = 0.7,
        **kwargs,
    ) -> Iterable[str] | str:
        reply = f"[mock:{self.model_path}] " + prompt[: max(20, min(len(prompt), 200))]
        reply += " ... (mock reply)"
        if stream:
            for ch in reply:
                yield ch
        else:
            return reply

    def embed(self, texts: List[str]) -> List[List[float]]:
        # very simple hashing embedding for tests; deterministic
        dim = 128
        vectors: List[List[float]] = []
        for text in texts:
            buf = [0.0] * dim
            for token in text.lower().split():
                h = int(hashlib.sha256(token.encode()).hexdigest(), 16)
                idx = h % dim
                buf[idx] += 1.0
            # L2 norm
            norm = math.sqrt(sum(v * v for v in buf)) or 1.0
            vectors.append([v / norm for v in buf])
        return vectors 