"""Head-to-head comparison on the current dataset (background job) and job status."""
from __future__ import annotations

from fastapi import APIRouter

from causaltwin.evaluation.intervention_eval import compare_methods

from ..common import GROUND_TRUTH_LABEL, clean, to_episode
from ..schemas import CompareRequest
from ..state import JOBS, STORE

router = APIRouter(tags=["scenarios"])


@router.post("/api/scenarios/compare")
def compare(req: CompareRequest):
    """Starts a job: CausalTwin, the ablation and four association-based baselines each pick an action for the
    same episode; every action is then applied in the GROUND-TRUTH simulator. Poll GET /api/jobs/{job_id}."""
    s = STORE.get(req.dataset_id)
    scm = s.require_model()
    ep = to_episode(req.episode)

    def work():
        boots = s.bootstraps(10)
        rows, full, drv = compare_methods(s.dataset, s.truth, scm, boots, ep, [req.target], 10, req.n_runs_true,
                                          9001, s.seed)
        return clean({"dataset_id": s.id, "target": req.target, "label": GROUND_TRUTH_LABEL +
                      " Each method's action was applied in the simulator.", "rows": rows,
                      "predictor_holdout_auc": {"all sensors": full[0].metrics.get("holdout_auc"),
                                                "drivers": drv[0].metrics.get("holdout_auc")}})

    job = JOBS.submit("compare", work)
    return {"job_id": job.id, "status": job.status}


@router.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    j = JOBS.get(job_id)
    return clean({"job_id": j.id, "kind": j.kind, "status": j.status, "result": j.result, "error": j.error,
                  "elapsed": (j.finished or __import__("time").time()) - j.created})
