"""Evaluation results produced by the scripts (the numbers reported in the README) and quick single-case runs."""
from __future__ import annotations

from fastapi import APIRouter, Query

from causaltwin.common.config import ROOT, load_config
from causaltwin.evaluation.intervention_eval import evaluate_case, headline_table

from ..common import clean
from ..schemas import EvaluationRunRequest
from ..state import JOBS, NotFound

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])
RES = ROOT / "experiments" / "results"
CONFIGS = {"final": "Final held-out evaluation (seeds 200-209)", "eval": "v1 evaluation (seeds 100-104)"}


@router.get("/results")
def results(config: str = Query("final", pattern="^(final|eval)$")):
    """Summaries written by scripts/run_*_eval.py and scripts/make_report.py. Read-only; nothing is recomputed."""
    import pandas as pd
    files = {k: RES / f"{k}_{config}_{s}.csv" for k, s in
             (("interventions", "raw"), ("discovery", "summary"), ("effects", "summary"))}
    missing = [str(p.name) for p in files.values() if not p.exists()]
    if missing:
        raise NotFound(f"Results for '{config}' not found ({missing}). Run the evaluation scripts first.")
    iv = pd.read_csv(files["interventions"])
    summ = pd.read_csv(RES / f"interventions_{config}_summary.csv")
    return clean({
        "config": config, "description": CONFIGS[config], "data_origin": "SIMULATED",
        "seeds": sorted(int(x) for x in iv.seed.unique()), "scenarios": sorted(iv.scenario.unique()),
        "headline": headline_table(iv).to_dict(orient="records"),
        "by_scenario": summ.to_dict(orient="records"),
        "effects": pd.read_csv(files["effects"]).to_dict(orient="records"),
        "discovery": pd.read_csv(files["discovery"]).to_dict(orient="records"),
        "report": f"experiments/results/REPORT_{config}.md",
    })


@router.post("/run")
def run_one(req: EvaluationRunRequest):
    """Starts a job evaluating ONE scenario/seed end-to-end with lighter settings. For exploration only; reported
    numbers come from the scripts with configs/final.toml."""
    cfg = load_config("configs/dev.toml")
    cfg["interventions"] |= {"targets": [0.2], "n_boot": 5, "n_runs_true": 200, "n_runs_est": 100}

    def work():
        rows, eff, meta = evaluate_case(req.scenario, req.seed, cfg)
        return clean({"scenario": req.scenario, "seed": req.seed, "note": "Quick run; not a reported result.",
                      "rows": rows, "effects": eff, "meta": meta})

    job = JOBS.submit("evaluation", work)
    return {"job_id": job.id, "status": job.status}


@router.get("/realdata")
def real_data_showcase():
    """Precomputed real-data showcase (NASA C-MAPSS FD001), written by scripts/run_cmapss_showcase.py."""
    import json
    f = RES / "cmapss_fd001.json"
    if not f.exists():
        raise NotFound("Real-data showcase not computed. Run scripts/run_cmapss_showcase.py with the C-MAPSS files.")
    return json.loads(f.read_text())
