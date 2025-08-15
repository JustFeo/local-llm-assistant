from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

from .memory import MemoryManager


def _read_text_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return path.read_text(errors="ignore")


def find_files(paths: List[Path]) -> List[Path]:
    out: List[Path] = []
    for p in paths:
        if p.is_dir():
            for ext in (".txt", ".md"):
                out.extend(p.rglob(f"*{ext}"))
        elif p.is_file() and p.suffix.lower() in {".txt", ".md"}:
            out.append(p)
    return out


def ingest(paths: List[Path], embed_fn, mem: MemoryManager, tag: Optional[str] = None) -> int:
    files = find_files(paths)
    texts = []
    file_paths = []
    for f in files:
        content = _read_text_file(f)
        if content.strip():
            texts.append(content)
            file_paths.append(f)
    if not texts:
        return 0
    embeddings = embed_fn(texts)
    count = 0
    for content, emb, f in zip(texts, embeddings, file_paths):
        mem.add_memory(
            text=content,
            summary=(content[:200] + "...") if len(content) > 200 else content,
            tags=[tag] if tag else ["ingest"],
            source=str(f),
            metadata={"path": str(f)},
            embedding=emb,
        )
        count += 1
    mem.vs.persist()
    return count 