"""Causal discovery (engine side) and the labelled ground-truth overlay."""
from __future__ import annotations

import time

from fastapi import APIRouter

from causaltwin.engine.discovery import discover
from causaltwin.engine.observational import conditional_failure_rates
from causaltwin.engine.scm import FittedSCM
from causaltwin.evaluation.graph_metrics import evaluate_graph

from ..common import GROUND_TRUTH_LABEL, clean, graph_json
from ..schemas import DiscoverRequest
from ..state import STORE, BadRequest

router = APIRouter(prefix="/api/causal", tags=["causal"])


@router.post("/discover")
def run_discovery(req: DiscoverRequest):
    """Discover a lagged causal graph from the observational data only, then fit the structural model on it."""
    s = STORE.get(req.dataset_id)
    t0 = time.time()
    with s.lock:
        g = discover(s.dataset, req.method, tau_max=req.tau_max, alpha=req.alpha)
        s.graph, s.graph_params = g, req.model_dump()
        s.scm = FittedSCM.fit(s.dataset, g)
        s.boots = None
    return clean({"dataset_id": s.id, "graph": graph_json(g, s.dataset.spec), "model": s.scm.describe(),
                  "model_warnings": s.scm.warnings, "seconds": round(time.time() - t0, 2)})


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
