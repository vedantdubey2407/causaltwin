"""Simulated data source (ground-truth simulator side)."""
from __future__ import annotations

import time

import numpy as np
from fastapi import APIRouter, Query

from causaltwin.simulator.scenarios import SCENARIOS, generate
from causaltwin.simulator.system import build_spec

from ..common import GROUND_TRUTH_LABEL, clean, spec_json
from ..schemas import GenerateRequest
from ..state import STORE, Session, new_id

router = APIRouter(prefix="/api/simulator", tags=["simulator"])


@router.post("/generate")
def generate_dataset(req: GenerateRequest):
    """Simulate `n_steps` minutes of plant history for a scenario. The engine only ever receives the
    observational sensor table; the true structure stays in the simulator."""
    t0 = time.time()
    ds, gt = generate(req.scenario, req.n_steps, seed=req.seed)
    s = STORE.add(Session(new_id(), req.scenario, req.seed, req.n_steps, ds, gt))
    cfg = gt.config
    return clean({
        "dataset_id": s.id, "scenario": req.scenario, "seed": req.seed, "n_steps": req.n_steps,
        "data_origin": "SIMULATED", "observed_variables": list(ds.df.columns),
        "missing_fraction": float(ds.df.isna().mean().mean()), "seconds": round(time.time() - t0, 2),
        "scenario_info": {"label": GROUND_TRUTH_LABEL, "hidden_variables": list(cfg.hide),
                          "regime_shift_at": gt.conditions.fouling_from, "noise_scale": cfg.noise_scale,
                          "measurement_noise": cfg.rel_meas_noise, "missing_rate": cfg.missing_rate,
                          "perturbed_physics": cfg.perturb_params > 0},
    })


@router.get("/status")
def status():
    sessions = STORE.list()
    return clean({
        "scenarios": list(SCENARIOS),
        "spec": spec_json(build_spec()),
        "datasets": [{"dataset_id": s.id, "scenario": s.scenario, "seed": s.seed, "n_steps": s.n_steps,
                      "has_graph": s.graph is not None, "has_bootstrap": s.boots is not None} for s in sessions],
        "current": sessions[-1].id if sessions else None,
    })


@router.get("/series")
def series(dataset_id: str | None = None, every: int = Query(5, ge=1, le=60),
           last: int | None = Query(None, ge=10, le=30000), variables: str | None = None):
    """Observed (SIMULATED) sensor series, down-sampled, for monitoring charts."""
    s = STORE.get(dataset_id)
    df = s.dataset.df
    if last:
        df = df.iloc[-last:]
    cols = [c for c in (variables.split(",") if variables else df.columns) if c in df.columns]
    d = df[cols].iloc[::every]
    regime = None
    if s.truth.conditions.fouling_from is not None:
        regime = {"label": GROUND_TRUTH_LABEL, "fouled": (d.index >= s.truth.conditions.fouling_from).tolist()}
    trips = {r.variable: r.limit for r in s.dataset.spec.trip_rules}
    return clean({"dataset_id": s.id, "data_origin": "SIMULATED", "step_minutes": every, "t": d.index.to_numpy(),
                  "series": {c: d[c].to_numpy(dtype=float) for c in cols}, "trip_limits": trips, "regime": regime,
                  "latest": {c: (float(df[c].dropna().iloc[-1]) if df[c].notna().any() else None) for c in cols},
                  "missing_last_100": {c: float(np.isnan(df[c].to_numpy(dtype=float)[-100:]).mean()) for c in cols}})
