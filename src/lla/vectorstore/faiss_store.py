from __future__ import annotations

import json
import os
from typing import List, Sequence, Tuple

import numpy as np

from .base import VectorStore


class _SimpleNumpyStore(VectorStore):
    def __init__(self, path: str, dim: int) -> None:
        self.path = path
        self.dim = dim
        self._ids: List[str] = []
        self._vecs = np.zeros((0, dim), dtype=np.float32)
        self._load()

    def _load(self) -> None:
        meta_path = self.path + ".meta.json"
        vec_path = self.path + ".npy"
        if os.path.exists(meta_path) and os.path.exists(vec_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                self._ids = data.get("ids", [])
                self.dim = data.get("dim", self.dim)
            self._vecs = np.load(vec_path)

    def add(self, ids: Sequence[str], vectors: List[List[float]]) -> None:
        vec = np.array(vectors, dtype=np.float32)
        if vec.shape[1] != self.dim:
            self.dim = vec.shape[1]
        self._vecs = np.vstack([self._vecs, vec])
        self._ids.extend(list(ids))

    def search(self, query: List[float], top_k: int = 5) -> List[Tuple[str, float]]:
        if len(self._ids) == 0:
            return []
        q = np.array(query, dtype=np.float32)
        q = q / (np.linalg.norm(q) + 1e-8)
        m = self._vecs
        m_norm = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-8)
        sims = m_norm @ q
        idxs = np.argsort(-sims)[:top_k]
        return [(self._ids[i], float(sims[i])) for i in idxs]

    def persist(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path + ".meta.json", "w", encoding="utf-8") as f:
            json.dump({"ids": self._ids, "dim": self.dim}, f)
        np.save(self.path + ".npy", self._vecs)


class FaissVectorStore(VectorStore):
    def __init__(self, path: str, dim: int) -> None:
        try:
            import faiss  # type: ignore
        except Exception:  # pragma: no cover
            # fallback to simple numpy-based index when faiss isn't present
            self._fallback = _SimpleNumpyStore(path, dim)
            self._faiss = None
            return

        self._fallback = None
        self._faiss = faiss  # type: ignore
        self.path = path
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self._ids: List[str] = []
        self._load()

    def _load(self) -> None:
        if self._fallback is not None:
            return self._fallback._load()  # type: ignore
        if os.path.exists(self.path):
            assert self._faiss is not None
            self.index = self._faiss.read_index(self.path)
            meta_path = self.path + ".ids.json"
            if os.path.exists(meta_path):
                with open(meta_path, "r", encoding="utf-8") as f:
                    self._ids = json.load(f)

    def add(self, ids: Sequence[str], vectors: List[List[float]]) -> None:
        if self._fallback is not None:
            return self._fallback.add(ids, vectors)
        vec = np.array(vectors, dtype=np.float32)
        # normalize for cosine similarity via inner product
        vec = vec / (np.linalg.norm(vec, axis=1, keepdims=True) + 1e-8)
        self.index.add(vec)
        self._ids.extend(list(ids))

    def search(self, query: List[float], top_k: int = 5) -> List[Tuple[str, float]]:
        if self._fallback is not None:
            return self._fallback.search(query, top_k)
        if len(self._ids) == 0:
            return []
        q = np.array([query], dtype=np.float32)
        q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
        sims, idxs = self.index.search(q, top_k)
        scores = sims[0].tolist()
        indices = idxs[0].tolist()
        results: List[Tuple[str, float]] = []
        for i, s in zip(indices, scores):
            if i == -1:
                continue
            results.append((self._ids[i], float(s)))
        return results

    def persist(self) -> None:
        if self._fallback is not None:
            return self._fallback.persist()
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        assert self._faiss is not None
        self._faiss.write_index(self.index, self.path)
        with open(self.path + ".ids.json", "w", encoding="utf-8") as f:
            json.dump(self._ids, f) 