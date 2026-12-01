"""Disk cache for slow, deterministic API results (the optimizer).

The key hashes everything the result depends on: the data the model was fitted on, the discovered graph, the
request and the seed. Same inputs give the same answer, so a cached result is identical to a recomputed one
(tested). Location: $CAUSALTWIN_CACHE_DIR (default .cache). Bump VERSION when the method changes.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "3"


def _dir(kind: str) -> Path:
    d = Path(os.environ.get("CAUSALTWIN_CACHE_DIR", ".cache")) / kind
    d.mkdir(parents=True, exist_ok=True)
    return d


def result_key(df: pd.DataFrame, graph: dict, request: dict, seed: int) -> str:
    h = hashlib.sha256(VERSION.encode())
    h.update(json.dumps(list(df.columns)).encode())
    h.update(np.ascontiguousarray(df.to_numpy(dtype=float)).tobytes())
    h.update(json.dumps(graph, sort_keys=True, default=str).encode())
    h.update(json.dumps(request, sort_keys=True, default=str).encode())
    h.update(str(seed).encode())
    return h.hexdigest()[:32]


def cache_get(kind: str, key: str):
    if os.environ.get("CAUSALTWIN_NO_RESULT_CACHE"):
        return None
    f = _dir(kind) / f"{key}.json"
    return json.loads(f.read_text()) if f.exists() else None


def cache_put(kind: str, key: str, value) -> None:
    if os.environ.get("CAUSALTWIN_NO_RESULT_CACHE"):
        return
    f = _dir(kind) / f"{key}.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, default=str))
    tmp.replace(f)
