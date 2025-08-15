from __future__ import annotations

from typing import List, Tuple

from rich.console import Console

from .backends.base import InferenceBackend
from .config import AppConfig
from .memory import MemoryManager
from .utils import compose_prompt, stream_print


def start_repl(cfg: AppConfig, backend: InferenceBackend) -> None:
    console = Console()
    mem = MemoryManager(dim=128)
    recent: List[str] = []

    console.print(
        f"Profile: default | model: {cfg.model.backend} | mem: {len(mem.list_memories(5))}"
    )
    console.print("Type /help for commands. Ctrl+C to exit.")

    while True:
        try:
            user = console.input("[bold green]> [/bold green]")
        except (KeyboardInterrupt, EOFError):
            console.print("bye!")
            break
        cmd = user.strip()
        if not cmd:
            continue
        if cmd in {"/q", "/quit", "/exit"}:
            console.print("bye!")
            break
        if cmd == "/help":
            console.print(
                "/remember <text> — save to memory; /mem <query> — search; /clear — reset recent"
            )
            continue
        if cmd.startswith("/remember "):
            text = cmd[len("/remember ") :].strip()
            emb = backend.embed([text])[0]
            mem_id = mem.add_memory(text=text, summary=text[:160], tags=["user"], embedding=emb)
            console.print(f"saved memory [{mem_id[:8]}]")
            continue
        if cmd.startswith("/mem "):
            q = cmd[len("/mem ") :].strip()
            qemb = backend.embed([q])[0]
            hits: List[Tuple] = mem.search(qemb, top_k=5)
            for item, score in hits:
                console.print(f"[{score:.3f}] {item.id[:8]} :: {item.summary or item.text[:120]}")
            continue
        if cmd == "/clear":
            recent.clear()
            console.print("recent cleared")
            continue

        # normal chat turn
        memories = [m.summary or m.text[:200] for m in mem.list_memories(limit=3)]
        prompt = compose_prompt(
            system_prompt="you are a helpful local assistant.",
            persona="math-tutor",
            memories=memories,
            recent_messages=recent[-4:],
            user_query=cmd,
        )
        out_iter = backend.generate(prompt, max_tokens=256, stream=True)
        stream_print(out_iter)
        recent.append(f"user: {cmd}")
        recent.append("assistant: (see above)")
