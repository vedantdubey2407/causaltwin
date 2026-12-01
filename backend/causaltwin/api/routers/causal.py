"""Causal discovery (engine side) and the labelled ground-truth overlay."""
from __future__ import annotations

import time

from fastapi import APIRouter

from causaltwin.engine.discovery import discover
from causaltwin.engine.dynamic import _link_coefs, adapt, detect_change, edge_stability, sliding_graphs
from causaltwin.engine.observational import conditional_failure_rates
from causaltwin.engine.refutation import effect_check
from causaltwin.engine.scm import FittedSCM
from causaltwin.evaluation.graph_metrics import evaluate_graph

from ..common import GROUND_TRUTH_LABEL, clean, graph_json
from ..schemas import DiscoverRequest, EffectCheckRequest
from ..state import STORE, BadRequest

router = APIRouter(prefix="/api/causal", tags=["causal"])


@router.post("/discover")
def run_discovery(req: DiscoverRequest):
    """Discover a lagged causal graph from the observational data only, then fit the structural model on it."""
    s = STORE.get(req.dataset_id)
    t0 = time.time()
    with s.lock:
        g = discover(s.dataset, req.method, tau_max=req.tau_max, alpha=req.alpha)
        fit_data, adapted, note = s.dataset, False, None
        if req.adaptive and req.method == "pcmci+":
            a = adapt(s.dataset, g, req.tau_max, req.alpha)
            fit_data, adapted, note = a.dataset, a.adapted, a.report.note
            g = a.graph
        s.graph, s.graph_params = g, req.model_dump()
        s.fit_data, s.adapted = fit_data, adapted
        s.scm = FittedSCM.fit(fit_data, g)
        s.boots = None
    return clean({"dataset_id": s.id, "graph": graph_json(g, s.dataset.spec), "model": s.scm.describe(),
                  "model_warnings": s.scm.warnings, "adapted": adapted, "adaptation_note": note,
                  "rows_used": len(fit_data.df), "seconds": round(time.time() - t0, 2)})


def dynamic_summary(s) -> dict:
    """Change report + sliding-window graphs for a session (cached)."""
    if s.dynamic is None:
        base = discover(s.dataset, "pcmci+")
        rep = detect_change(s.dataset, base)
        wins = sliding_graphs(s.dataset)
        seen, key = set(), []
        for l in rep.links:  # strongest change per pair of variables, up to 3 pairs
            if (l.source, l.target) not in seen:
                seen.add((l.source, l.target))
                key.append((l.source, l.target, l.lag))
            if len(key) == 3:
                break
        key = key or \
              [k for k in (("pump_speed", "coolant_flow", 0), ("coolant_flow", "temperature", 1), ("load", "temperature", 1))
               if k in base.directed()]
        timeline = []
        for w in wins:
            co = _link_coefs(s.dataset.df.iloc[w.start:w.end], base)
            timeline.append({"start": w.start, "end": w.end, "mid": (w.start + w.end) / 2, "n_links": len(w.graph.directed()),
                             "coef": {f"{a}->{b}@{l}": co.get((a, b, l), (None,))[0] for a, b, l in key}})
        s.dynamic = {
            "change": {"detected": rep.detected, "change_at": rep.change_at, "note": rep.note, "max_z": rep.score,
                       "links": [{"source": l.source, "target": l.target, "lag": l.lag, "before": l.before,
                                  "after": l.after, "z": l.z, "relative_change": l.rel_change}
                                 for l in rep.links if (l.source, l.target, l.lag) in set(key)]},
            "windows": [{"start": w.start, "end": w.end,
                         "edges": sorted(f"{a}->{b}" for a, b, _ in w.graph.directed())} for w in wins],
            "stability": edge_stability(wins), "timeline": timeline, "tracked_links": [f"{a}->{b}@{l}" for a, b, l in key],
        }
    return s.dynamic


@router.get("/dynamic")
def dynamic(dataset_id: str | None = None):
    """Is the causal structure changing? Regime-change test on link strengths, sliding-window graphs and link
    stability (share of windows in which each link was found). Uses observational data only."""
    s = STORE.get(dataset_id)
    with s.lock:
        return clean({"dataset_id": s.id, "adapted_model": s.adapted, **dynamic_summary(s)})


@router.post("/effect-check")
def check_effect(req: EffectCheckRequest):
    """DoWhy: back-door adjusted effect of `treatment` on the next-`horizon`-minute mean of `outcome`, next to the
    naive association, with placebo / random-common-cause / data-subset refutations."""
    s = STORE.get(req.dataset_id)
    if s.graph is None:
        raise BadRequest("Run causal discovery for this dataset first (POST /api/causal/discover).")
    return clean({"dataset_id": s.id, **effect_check(s.model_data, s.graph, req.treatment, req.outcome, req.horizon)})


@router.get("/graph")
def get_graph(dataset_id: str | None = None, include_truth: bool = False):
    """The discovered graph. With include_truth=true the response also carries the simulator's true graph and
    recovery metrics, clearly separated and labelled."""
    s = STORE.get(dataset_id)
    if s.graph is None:
        raise BadRequest("No graph yet for this dataset. POST /api/causal/discover first.")
    out = {"dataset_id": s.id, "graph": graph_json(s.graph, s.dataset.spec), "params": s.graph_params}
    if include_truth:
        observed = set(s.dataset.df.columns)
        out["ground_truth"] = {
            "label": GROUND_TRUTH_LABEL,
            "edges": [{"source": a, "target": b, "lag": l} for a, b, l in sorted(s.truth.edges)
                      if a != b and a in observed and b in observed],
            "metrics": evaluate_graph(s.graph, s.truth.edges),
        }
    return clean(out)


@router.get("/observational")
def seeing(dataset_id: str | None = None):
    """SEEING: failure rate in history when each variable was high vs low (association, not causation)."""
    s = STORE.get(dataset_id)
    rows = conditional_failure_rates(s.dataset).to_dict(orient="records")
    return clean({"dataset_id": s.id, "kind": "observational association P(failure | X high) vs P(failure | X low)",
                  "rows": rows})
