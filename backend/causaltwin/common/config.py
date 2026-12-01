"""Experiment configuration (TOML). dev.toml is small and fast; eval.toml is frozen and is the only
config used for reported numbers."""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def load_config(path: str | os.PathLike | None = None) -> dict:
    p = Path(path or os.environ.get("CAUSALTWIN_CONFIG", ROOT / "configs" / "dev.toml"))
    if not p.is_absolute():
        p = ROOT / p
    with p.open("rb") as f:
        cfg = tomllib.load(f)
    cfg["_path"] = str(p)
    return cfg
