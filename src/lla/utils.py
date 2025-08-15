from __future__ import annotations

import sys
import time
from typing import Dict, List, Sequence

from .backends.base import InferenceBackend, get_backend_class


def load_backend(backend_name: str, model_path: str):
    klass = get_backend_class(backend_name)
    backend: InferenceBackend = klass()
    backend.load_model(model_path)
    return backend


def compose_prompt(
    system_prompt: str,
    persona: str,
    memories: Sequence[str],
    recent_messages: Sequence[str],
    user_query: str,
) -> str:
    lines: List[str] = []
    lines.append(f"[system]\n{system_prompt}\n")
    if persona:
        lines.append(f"[persona]\n{persona}\n")
    if memories:
        lines.append("[memories]\n" + "\n".join(f"- {m}" for m in memories) + "\n")
    if recent_messages:
        lines.append("[recent]\n" + "\n".join(recent_messages) + "\n")
    lines.append("[user]\n" + user_query + "\n")
    return "\n".join(lines)


def stream_print(iterable, delay: float = 0.0) -> None:
    for chunk in iterable:
        sys.stdout.write(chunk)
        sys.stdout.flush()
        if delay:
            time.sleep(delay)
    print() 