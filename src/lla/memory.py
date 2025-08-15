from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np  # noqa: F401

from .config import get_lla_home
from .vectorstore.faiss_store import FaissVectorStore


@dataclass
class MemoryItem:
    id: str
    text: str
    summary: str
    tags: List[str]
    source: str
    created_at: float
    last_used_at: float
    metadata: Dict[str, Any]


class MemoryManager:
    def __init__(self, dim: int = 128) -> None:
        self.home = get_lla_home()
        self.db_path = self.home / "mem.db"
        self.index_path = str(self.home / "vectors" / "faiss.index")
        self.dim = dim
        self.home.mkdir(parents=True, exist_ok=True)
        (self.home / "vectors").mkdir(parents=True, exist_ok=True)
        self._init_db()
        self.vs = FaissVectorStore(self.index_path, dim=dim)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                  id TEXT PRIMARY KEY,
                  text TEXT,
                  summary TEXT,
                  tags TEXT,
                  source TEXT,
                  created_at REAL,
                  last_used_at REAL,
                  metadata TEXT
                );
                """
            )
            con.commit()

    def add_memory(
        self,
        text: str,
        summary: Optional[str] = None,
        tags: Optional[Sequence[str]] = None,
        source: str = "user",
        metadata: Optional[Dict[str, Any]] = None,
        embedding: Optional[List[float]] = None,
    ) -> str:
        mem_id = str(uuid.uuid4())
        now = time.time()
        with self._connect() as con:
            con.execute(
                (
                    "INSERT INTO memories (id, text, summary, tags, source, created_at, last_used_at, metadata)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
                ),
                (
                    mem_id,
                    text,
                    summary or "",
                    json.dumps(list(tags or [])),
                    source,
                    now,
                    now,
                    json.dumps(metadata or {}),
                ),
            )
            con.commit()
        if embedding is not None:
            self.vs.add([mem_id], [embedding])
            self.vs.persist()
        return mem_id

    def get(self, mem_id: str) -> Optional[MemoryItem]:
        with self._connect() as con:
            cur = con.execute(
                (
                    "SELECT id, text, summary, tags, source, created_at, last_used_at, metadata"
                    " FROM memories WHERE id = ?"
                ),
                (mem_id,),
            )
            row = cur.fetchone()
        if not row:
            return None
        return MemoryItem(
            id=row[0],
            text=row[1],
            summary=row[2],
            tags=json.loads(row[3] or "[]"),
            source=row[4],
            created_at=float(row[5]),
            last_used_at=float(row[6]),
            metadata=json.loads(row[7] or "{}"),
        )

    def list_memories(self, limit: int = 50) -> List[MemoryItem]:
        with self._connect() as con:
            cur = con.execute(
                (
                    "SELECT id, text, summary, tags, source, created_at, last_used_at, metadata "
                    "FROM memories ORDER BY created_at DESC LIMIT ?"
                ),
                (limit,),
            )
            rows = cur.fetchall()
        return [
            MemoryItem(
                id=row[0],
                text=row[1],
                summary=row[2],
                tags=json.loads(row[3] or "[]"),
                source=row[4],
                created_at=float(row[5]),
                last_used_at=float(row[6]),
                metadata=json.loads(row[7] or "{}"),
            )
            for row in rows
        ]

    def export(self, out_path: Path) -> None:
        data = [m.__dict__ for m in self.list_memories(limit=1000000)]
        out_path.write_text(json.dumps(data, indent=2))

    def clear(self) -> None:
        with self._connect() as con:
            con.execute("DELETE FROM memories")
            con.commit()
        # reset vector store by re-creating empty store
        self.vs = FaissVectorStore(self.index_path, dim=self.dim)
        self.vs.persist()

    def search(
        self, query_embedding: List[float], top_k: int = 5
    ) -> List[Tuple[MemoryItem, float]]:
        hits = self.vs.search(query_embedding, top_k=top_k)
        results: List[Tuple[MemoryItem, float]] = []
        for mem_id, score in hits:
            item = self.get(mem_id)
            if item:
                results.append((item, score))
        return results
