"""Precompute the dashboard's default view for every scenario (seed 0), so the first page load is fast.

Runs the same API calls the dashboard makes on load: generate -> discover -> recommend (default request).
Results go to $CAUSALTWIN_CACHE_DIR. Each result is deterministic, so this only saves time; it does not change
any number. Used by the Dockerfile at build time.
"""
import sys
import time

from fastapi.testclient import TestClient

from causaltwin.api.main import app
from causaltwin.simulator.scenarios import SCENARIOS

DEFAULT_REC = {"target": 0.2, "max_actions": 2, "knobs": None, "history_check": True, "verify_in_simulator": False,
               "episode": {"load": 92, "ambient_temp": 38, "horizon": 120}}   # matches frontend DEFAULT_EPISODE


def main(scenarios):
    c = TestClient(app)
    for name in scenarios:
        t0 = time.time()
        g = c.post("/api/simulator/generate", json={"scenario": name, "seed": 0})
        g.raise_for_status()
        did = g.json()["dataset_id"]
        c.post("/api/causal/discover", json={"dataset_id": did}).raise_for_status()
        c.post("/api/intervention/recommend", json={"dataset_id": did, **DEFAULT_REC}).raise_for_status()
        print(f"{name:20s} {time.time() - t0:6.1f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(SCENARIOS))
