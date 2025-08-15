from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional  # noqa: F401

import yaml


def get_lla_home() -> Path:
    from os import environ

    home = environ.get("LLA_HOME")
    if home:
        return Path(home).expanduser()
    return Path.home() / ".local" / "lla"


@dataclass
class ModelConfig:
    backend: str = "mock"
    model_path: str = ""


@dataclass
class MemoryConfig:
    store: str = "sqlite"
    vector_db: str = "faiss"


@dataclass
class AppConfig:
    model: ModelConfig
    memory: MemoryConfig


DEFAULT_CONFIG = AppConfig(model=ModelConfig(), memory=MemoryConfig())


def config_path() -> Path:
    return Path.home() / ".config" / "lla" / "config.yaml"


def load_config() -> AppConfig:
    path = config_path()
    if not path.exists():
        save_config(DEFAULT_CONFIG)
        return DEFAULT_CONFIG
    data = yaml.safe_load(path.read_text()) or {}
    model = data.get("model", {})
    memory = data.get("memory", {})
    return AppConfig(
        model=ModelConfig(
            backend=model.get("backend", DEFAULT_CONFIG.model.backend),
            model_path=model.get("model_path", DEFAULT_CONFIG.model.model_path),
        ),
        memory=MemoryConfig(
            store=memory.get("store", DEFAULT_CONFIG.memory.store),
            vector_db=memory.get("vector_db", DEFAULT_CONFIG.memory.vector_db),
        ),
    )


def save_config(cfg: AppConfig) -> None:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "model": {"backend": cfg.model.backend, "model_path": cfg.model.model_path},
        "memory": {"store": cfg.memory.store, "vector_db": cfg.memory.vector_db},
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False))
