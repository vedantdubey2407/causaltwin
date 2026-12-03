"""Measure training time, end-to-end latency and peak memory (for the submission deck).

Cold = no discovery cache and no result cache. Runs on CPU only; CausalTwin uses no GPU and no LLM.
Writes experiments/results/runtime.json. Usage: python scripts/measure_runtime.py
"""
import json
import os
import platform
import resource
import statistics
import sys
import tempfile
import time
from pathlib import Path

os.environ["CAUSALTWIN_CACHE_DIR"] = tempfile.mkdtemp()
os.environ["CAUSALTWIN_NO_RESULT_CACHE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from causaltwin.baselines.predictor import train_predictor  # noqa: E402
from causaltwin.common.config import ROOT  # noqa: E402
from causaltwin.engine.discovery import discover  # noqa: E402
from causaltwin.engine.optimizer import OptimizerConfig, recommend  # noqa: E402
from causaltwin.engine.scm import FittedSCM  # noqa: E402
from causaltwin.simulator.scenarios import generate  # noqa: E402
from causaltwin.simulator.system import RISK_EPISODE  # noqa: E402


def timed(f):
    t0 = time.perf_counter()
    out = f()
    return out, round(time.perf_counter() - t0, 2)


def stages(seed):
    (ds, _), t_sim = timed(lambda: generate("clean", n_steps=10000, seed=seed))
    g, t_disc = timed(lambda: discover(ds, use_cache=False))
    scm, t_fit = timed(lambda: FittedSCM.fit(ds, g))
    boots, t_boot = timed(lambda: scm.bootstrap(ds, n_boot=10, seed=seed))
    rec, t_opt = timed(lambda: recommend(scm, ds, RISK_EPISODE, OptimizerConfig(target=0.2, seed=seed), boots=boots))
    _, t_xgb = timed(lambda: train_predictor(ds, seed=seed))
    return {"seed": seed, "simulate_10k_minutes_s": t_sim, "pcmci_discovery_s": t_disc, "scm_fit_s": t_fit,
            "scm_bootstrap_10_refits_s": t_boot, "optimizer_recommend_s": t_opt,
            "xgboost_baseline_train_s": t_xgb, "candidates_searched": rec.n_candidates if hasattr(rec, "n_candidates") else None}


def api_flow():
    from fastapi.testclient import TestClient
    from causaltwin.api.main import app
    c = TestClient(app)
    out = {}
    t0 = time.perf_counter()
    did = c.post("/api/simulator/generate", json={"scenario": "clean", "seed": 11}).json()["dataset_id"]
    out["generate_s"] = round(time.perf_counter() - t0, 2)
    t1 = time.perf_counter(); c.post("/api/causal/discover", json={"dataset_id": did}).raise_for_status()
    out["discover_s"] = round(time.perf_counter() - t1, 2)
    body = {"dataset_id": did, "target": 0.2, "episode": {"load": 92, "ambient_temp": 38, "horizon": 120}}
    t2 = time.perf_counter(); c.post("/api/intervention/recommend", json=body).raise_for_status()
    out["recommend_s"] = round(time.perf_counter() - t2, 2)
    out["total_cold_s"] = round(time.perf_counter() - t0, 2)
    t3 = time.perf_counter()
    c.post("/api/intervention/simulate", json={"dataset_id": did, "actions": [{"variable": "pump_speed", "kind": "shift", "value": 15}],
                                               "episode": body["episode"]}).raise_for_status()
    out["what_if_simulate_s"] = round(time.perf_counter() - t3, 2)
    return out


if __name__ == "__main__":
    runs = [stages(s) for s in (11, 12, 13)]
    keys = [k for k in runs[0] if k.endswith("_s")]
    summary = {k: {"median": statistics.median(r[k] for r in runs), "min": min(r[k] for r in runs),
                   "max": max(r[k] for r in runs)} for k in keys}
    flow = api_flow()
    res = {
        "hardware": {"cpu": platform.processor() or platform.machine(), "logical_cpus": os.cpu_count(),
                     "python": platform.python_version(), "gpu": "none (CPU only)"},
        "note": "Cold runs (no caches), clean scenario, 10,000-minute history, seeds 11-13 (not used elsewhere).",
        "pipeline_stage_seconds": summary,
        "runs": runs,
        "api_end_to_end_cold": flow,
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "llm_tokens": 0,
    }
    out = ROOT / "experiments" / "results" / "runtime.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
