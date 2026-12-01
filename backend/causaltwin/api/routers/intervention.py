"""What-if simulation and minimum-cost recommendation on the fitted causal model."""
from __future__ import annotations

import time

import numpy as np
from fastapi import APIRouter

from causaltwin.common.interventions import Intervention
from causaltwin.engine.optimizer import OptimizerConfig, causal_paths, history_calibration, recommend
from causaltwin.evaluation.oracle import label, true_failure

from ..cache import cache_get, cache_put, result_key
from ..common import GROUND_TRUTH_LABEL, band, clean, to_episode
from ..schemas import RecommendRequest, SimulateRequest
from ..state import STORE, BadRequest
from .causal import dynamic_summary

router = APIRouter(prefix="/api/intervention", tags=["intervention"])
TRAJ_VARS = ("temperature", "degradation", "vibration", "coolant_flow", "fan_speed", "load")


def _truth(s, ep, acts, n_runs=400):
    fouled = s.truth.conditions.fouling_from is not None
    return true_failure(s.truth.params, s.dataset.spec, ep, acts, n_runs, 9001, fouled)


@router.post("/simulate")
def simulate(req: SimulateRequest):
    """Estimated P(failure | do(actions)) vs no action, with trajectories. The intervention replaces or shifts the
    variable's structural equation in the fitted model and is propagated through it."""
    s = STORE.get(req.dataset_id)
    scm = s.require_model()
    unknown = [a.variable for a in req.actions if a.variable not in scm.names]
    if unknown:
        raise BadRequest(f"Unknown or unobserved variable(s): {unknown}. Model variables: {scm.names}")
    acts = [Intervention(a.variable, a.kind, a.value) for a in req.actions]
    ep = to_episode(req.episode)
    t0 = time.time()
    base_roll = scm.simulate(ep, [], req.n_runs, req.seed)
    act_roll = scm.simulate(ep, acts, req.n_runs, req.seed)
    raw = scm.batch_failure(ep, [[], acts], req.n_runs, req.seed)
    out = {"dataset_id": s.id, "actions": label(acts),
           "estimate": {"source": "causal engine (fitted SCM on discovered graph)",
                        "no_action": raw[0].__dict__, "with_action": raw[1].__dict__,
                        "risk_change": raw[1].p - raw[0].p}}
    if req.uncertainty:
        boots = s.bootstraps(10)
        hist, calib = history_calibration(scm, s.model_data, ep, boots, 200, req.seed)
        P = np.array([[f.p for f in b.batch_failure(ep, [[], acts], 200, req.seed, calib)] for b in boots])
        out["calibrated"] = {
            "history": hist, "calibration": calib,
            "no_action": {"median": float(np.median(P[:, 0])), "p10": float(np.quantile(P[:, 0], 0.1)),
                          "p90": float(np.quantile(P[:, 0], 0.9))},
            "with_action": {"median": float(np.median(P[:, 1])), "p10": float(np.quantile(P[:, 1], 0.1)),
                            "p90": float(np.quantile(P[:, 1], 0.9))},
            "note": "Bootstrap band = parameter uncertainty for the discovered graph; it does not cover links the "
                    "discovery missed."}
    w0 = max(ep.burn_in - 60, 0)
    out["trajectories"] = {
        "t": np.arange(w0, ep.burn_in + ep.horizon, 2) - ep.burn_in, "episode_starts_at": 0,
        "variables": {v: {"no_action": band(base_roll.states[:, w0:, scm.names.index(v)]),
                          "with_action": band(act_roll.states[:, w0:, scm.names.index(v)])}
                      for v in TRAJ_VARS if v in scm.names},
        "trip_limits": {r.variable: r.limit for r in scm.spec.trip_rules}}
    out["paths"] = {a.variable: causal_paths(scm, a.variable)[:5] for a in acts}
    if req.verify_in_simulator:
        tb, ta = _truth(s, ep, []), _truth(s, ep, acts)
        out["ground_truth_check"] = {"label": GROUND_TRUTH_LABEL, "no_action": tb.__dict__, "with_action": ta.__dict__,
                                     "risk_change": ta.p - tb.p}
    out["seconds"] = round(time.time() - t0, 2)
    return clean(out)


@router.post("/recommend")
def recommend_action(req: RecommendRequest):
    """Cheapest searched action whose upper-quantile estimated failure risk is within the target."""
    s = STORE.get(req.dataset_id)
    scm = s.require_model()
    actionable = {a.name for a in scm.spec.actionable}
    if req.knobs is not None:
        bad = [k for k in req.knobs if k not in actionable or k not in scm.names]
        if bad:
            raise BadRequest(f"Not actionable / not observed: {bad}. Actionable: {sorted(actionable & set(scm.names))}")
    ep = to_episode(req.episode)
    t0 = time.time()
    cfg = OptimizerConfig(target=req.target, max_actions=req.max_actions, quantile=req.quantile,
                          knobs=tuple(req.knobs) if req.knobs else None, history_check=req.history_check,
                          seed=s.seed)
    key = result_key(s.model_data.df, s.graph.to_dict(), req.model_dump(exclude={"dataset_id", "verify_in_simulator"}), s.seed)
    rec_dict = cache_get("recommend", key)
    if rec_dict is None:
        rec_dict = clean(recommend(scm, s.model_data, ep, cfg, boots=s.bootstraps(cfg.n_boot)).to_dict())
        cache_put("recommend", key, rec_dict)
    rec = rec_dict
    out = {"dataset_id": s.id, "recommendation": rec_dict, "seconds": round(time.time() - t0, 2)}
    with s.lock:
        dyn = dynamic_summary(s)["change"]
    if dyn["detected"]:
        top = dyn["links"][0] if dyn["links"] else None
        msg = (f"Regime change detected around minute {dyn['change_at']:,}"
               + (f": the {top['source']} -> {top['target']} link changed from {top['before']:.3g} to {top['after']:.3g}" if top else "")
               + ". The plant may now behave outside the range of the data, so this recommendation is less reliable."
               + ("" if s.adapted else " Consider re-learning from data since the change."))
        out["recommendation"]["warnings"].insert(0, msg)
    out["regime_change"] = dyn
    if req.verify_in_simulator:
        checks = [("no action", [])]
        for r in ([rec["best"]] if rec["best"] else []) + rec["alternatives"]:
            checks.append((r["label"], [Intervention(a["variable"], a["kind"], a["value"]) for a in r["actions"]]))
        out["ground_truth_check"] = {"label": GROUND_TRUTH_LABEL,
                                     "results": [{"action": lbl, **_truth(s, ep, acts).__dict__} for lbl, acts in checks]}
    return clean(out)
