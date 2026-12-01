"""Small helpers shared by the routers."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from causaltwin.common.spec import Episode, SystemSpec
from causaltwin.engine.graph_model import CausalGraph

from .schemas import EpisodeIn

GROUND_TRUTH_LABEL = ("GROUND TRUTH from the simulator. Shown for evaluation only; the causal engine never "
                      "sees it.")


def to_episode(e: EpisodeIn) -> Episode:
    return Episode(pre={"load": e.normal_load, "ambient_temp": e.normal_ambient_temp},
                   during={"load": e.load, "ambient_temp": e.ambient_temp}, burn_in=300, horizon=e.horizon)


def clean(o: Any) -> Any:
    """JSON-safe: numpy -> python, NaN/inf -> None, tuples -> lists."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def spec_json(spec: SystemSpec, observed: list[str] | None = None) -> dict:
    act = {a.name: a for a in spec.actionable}
    trips = {r.variable: r for r in spec.trip_rules}
    return {
        "variables": [{"name": v.name, "unit": v.unit, "kind": v.kind, "description": v.description,
                       "observed": observed is None or v.name in observed, "actionable": v.name in act,
                       "trip_limit": trips[v.name].limit if v.name in trips else None} for v in spec.variables],
        "actionable": [{"name": a.name, "lower": a.lower, "upper": a.upper, "cost_per_unit": a.cost_per_unit,
                        "step": a.step} for a in spec.actionable],
        "trip_rules": [{"variable": r.variable, "limit": r.limit, "direction": r.direction} for r in spec.trip_rules],
        "horizon_steps": spec.horizon_steps, "step_seconds": spec.step_seconds,
    }


def graph_json(graph: CausalGraph, spec: SystemSpec) -> dict:
    act = {a.name for a in spec.actionable}
    trips = {r.variable for r in spec.trip_rules}
    kinds = {v.name: v.kind for v in spec.variables}
    return {
        "method": graph.method, "tau_max": graph.tau_max, "alpha": graph.alpha,
        "nodes": [{"id": v, "kind": kinds.get(v, "sensor"), "actionable": v in act, "trip_variable": v in trips}
                  for v in graph.variables],
        "edges": [{"source": e.source, "target": e.target, "lag": e.lag, "kind": e.kind,
                   "strength": e.strength, "p_value": e.p_value} for e in graph.edges if e.source != e.target],
        "self_dependence": sorted({e.source for e in graph.edges if e.source == e.target}),
        "warnings": graph.warnings,
        "meta": {k: v for k, v in graph.meta.items() if k in ("test", "n_samples", "from_cache", "scenario", "seed",
                                                                "data_origin")},
    }


def band(x: np.ndarray, every: int = 2) -> dict:
    """Mean and 10/90% band over runs, for a (runs, steps) array."""
    x = x[:, ::every]
    return {"mean": x.mean(0), "p10": np.quantile(x, 0.1, axis=0), "p90": np.quantile(x, 0.9, axis=0)}
