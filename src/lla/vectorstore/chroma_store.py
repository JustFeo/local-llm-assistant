from __future__ import annotations

from typing import List, Sequence, Tuple

from .base import VectorStore


class ChromaVectorStore(VectorStore):  # pragma: no cover - optional
    def __init__(self, collection: str = "lla", persist_directory: str | None = None) -> None:
        try:
            import chromadb
            from chromadb.config import Settings
        except Exception as exc:
            raise RuntimeError(
                "chromadb not installed. Install extras: pip install '.[chroma]'"
            ) from exc
        self.client = chromadb.Client(
            Settings(allow_reset=True, persist_directory=persist_directory)
        )
        self.collection = self.client.get_or_create_collection(collection_name=collection)

    def add(self, ids: Sequence[str], vectors: List[List[float]]) -> None:
        # Chroma expects documents or metadatas; we pass empty docs to use purely as vector DB
        self.collection.add(ids=list(ids), embeddings=vectors, documents=[""] * len(ids))

    def search(self, query: List[float], top_k: int = 5) -> List[Tuple[str, float]]:
        res = self.collection.query(query_embeddings=[query], n_results=top_k)
        ids = res.get("ids", [[]])[0]
        dists = res.get("distances", [[]])[0]
        # distances are typically L2; convert to score (rough)
        scores = [1.0 / (1.0 + float(d)) for d in dists]
        return list(zip(ids, scores))

    def persist(self) -> None:
        # chroma persists automatically when persist_directory is set
        return None
