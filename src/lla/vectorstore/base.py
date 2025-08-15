from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Sequence, Tuple


class VectorStore(ABC):
    @abstractmethod
    def add(self, ids: Sequence[str], vectors: List[List[float]]) -> None:
        raise NotImplementedError

    @abstractmethod
    def search(self, query: List[float], top_k: int = 5) -> List[Tuple[str, float]]:
        """Return list of (id, score) with higher score = better."""
        raise NotImplementedError

    @abstractmethod
    def persist(self) -> None:
        raise NotImplementedError 