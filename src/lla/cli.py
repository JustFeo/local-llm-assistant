from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich import print as rprint  # noqa: F401

from .backends.base import get_backend_class
from .config import load_config
from .ingestion import ingest as ingest_fn
from .memory import MemoryManager
from .repl import start_repl
from .utils import compose_prompt

app = typer.Typer(help="local llm assistant")


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    query: Optional[str] = typer.Argument(None, help="one-shot mode if provided"),
):
    """Entry point: REPL if no query and no subcommand, one-shot if query provided."""
    if ctx.invoked_subcommand is not None:
        return
    cfg = load_config()
    backend_cls = get_backend_class(cfg.model.backend)
    backend = backend_cls()
    backend.load_model(cfg.model.model_path)

    if query is None:
        start_repl(cfg, backend)
    else:
        mem = MemoryManager(dim=128)
        memories = [m.summary or m.text[:200] for m in mem.list_memories(limit=3)]
        prompt = compose_prompt(
            system_prompt="you are a helpful local assistant.",
            persona="math-tutor",
            memories=memories,
            recent_messages=[],
            user_query=query,
        )
        out = backend.generate(prompt, max_tokens=256, stream=False)
        # handle generator-style backends gracefully
        if isinstance(out, str):
            rprint(out)
        else:
            for chunk in out:
                print(chunk, end="")
            print()


@app.command()
def config(open_file: bool = typer.Option(False, "--open", help="open config file")):
    """Show or open config file path."""
    from .config import config_path

    path = config_path()
    rprint({"config_path": str(path)})
    if open_file:
        typer.launch(str(path))


@app.command()
def ingest(path: Path = typer.Argument(..., help="path to docs"), tag: Optional[str] = None):
    cfg = load_config()
    backend = get_backend_class(cfg.model.backend)()
    backend.load_model(cfg.model.model_path)
    mem = MemoryManager(dim=128)
    count = ingest_fn([path], embed_fn=backend.embed, mem=mem, tag=tag)
    rprint({"ingested": count})


mem_app = typer.Typer(help="memory ops")


@mem_app.command("add")
def mem_add(text: str = typer.Argument(...), tags: Optional[str] = typer.Option(None, "--tags")):
    backend = get_backend_class(load_config().model.backend)()
    backend.load_model(load_config().model.model_path)
    mem = MemoryManager(dim=128)
    emb = backend.embed([text])[0]
    tag_list = [t.strip() for t in (tags or "").split(",") if t.strip()] if tags else []
    mem_id = mem.add_memory(text=text, summary=text[:160], tags=tag_list, embedding=emb)
    rprint({"id": mem_id})


@mem_app.command("search")
def mem_search(q: str = typer.Argument(...), top: int = typer.Option(5, "--top")):
    backend = get_backend_class(load_config().model.backend)()
    backend.load_model(load_config().model.model_path)
    mem = MemoryManager(dim=128)
    qemb = backend.embed([q])[0]
    hits = mem.search(qemb, top_k=top)
    out = [
        {"id": m.id, "score": float(score), "summary": m.summary or m.text[:200], "tags": m.tags}
        for m, score in hits
    ]
    rprint(out)


@mem_app.command("list")
def mem_list(limit: int = typer.Option(50, "--limit")):
    mem = MemoryManager(dim=128)
    out = [
        {"id": m.id, "summary": m.summary or m.text[:200], "tags": m.tags, "source": m.source}
        for m in mem.list_memories(limit=limit)
    ]
    rprint(out)


@mem_app.command("export")
def mem_export(out: Path = typer.Option(Path("memories.json"), "--out")):
    mem = MemoryManager(dim=128)
    mem.export(out)
    rprint({"exported": str(out)})


@mem_app.command("clear")
def mem_clear(confirm: bool = typer.Option(False, "--confirm", help="confirm deletion")):
    if not confirm:
        rprint("Add --confirm to actually clear memory")
        raise typer.Exit(code=1)
    mem = MemoryManager(dim=128)
    mem.clear()
    rprint({"cleared": True})


app.add_typer(mem_app, name="mem")


snap_app = typer.Typer(help="conversation snapshots (minimal stub)")


@snap_app.command("save")
def snap_save(name: str):
    # very lightweight stub; real convo history would be tracked elsewhere
    home = Path.home() / ".local" / "lla" / "snapshots"
    home.mkdir(parents=True, exist_ok=True)
    p = home / f"{name}.json"
    p.write_text(json.dumps({"name": name, "ts": __import__("time").time()}))
    rprint({"saved": str(p)})


@snap_app.command("load")
def snap_load(name: str):
    p = Path.home() / ".local" / "lla" / "snapshots" / f"{name}.json"
    if not p.exists():
        rprint({"error": "not found"})
        raise typer.Exit(code=1)
    rprint(json.loads(p.read_text()))


app.add_typer(snap_app, name="snapshot")
