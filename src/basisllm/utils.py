"""Shared helpers for paths, seeding, JSON I/O and device selection."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any


def repo_root() -> Path:
    """Return the repository root (the workspace directory containing pyproject.toml)."""
    return Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path) -> Path:
    """Resolve a path relative to the repository root unless it is already absolute."""
    p = Path(path)
    return p if p.is_absolute() else repo_root() / p


def display_path(path: str | Path) -> str:
    """Return a repo-relative POSIX path for reports, so no machine-specific path is recorded."""
    p = resolve_path(path).resolve()
    root = repo_root().resolve()
    return p.relative_to(root).as_posix() if p.is_relative_to(root) else p.name


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU + CUDA) as far as practical."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def pick_device(requested: str = "auto") -> str:
    """Pick CUDA when available, otherwise CPU."""
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    return requested


def read_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")


def env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}
