"""Intervention evaluation (the validation table). Usage:
    python scripts/run_intervention_eval.py [configs/eval.toml] [--workers 2]

Resumable: each (scenario, seed) case is written to experiments/results/cases/<config>/ as it finishes;
existing case files are reused. Then all cases are merged into:
    interventions_<config>_raw.csv, effects_<config>_raw.csv, cases_<config>_meta.csv
Data are SIMULATED; the ground truth is used only to apply and score actions.
"""
import argparse
import json
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import pandas as pd  # noqa: E402

from causaltwin.common.config import ROOT, load_config  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def _run(args):
    scenario, seed, cfg, out = args
    from causaltwin.baselines import predictor
    predictor.PARAMS["n_jobs"] = 1
    from causaltwin.evaluation.intervention_eval import evaluate_case
    rows, eff, meta = evaluate_case(scenario, seed, cfg)
    (out / f"{scenario}_{seed}.json").write_text(json.dumps({"rows": rows, "effects": eff, "meta": meta}, default=float))
    return scenario, seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="configs/eval.toml")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = ROOT / "experiments" / "results" / "cases" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    c = cfg["interventions"]
    todo = [(s, seed, cfg, out) for s in c["scenarios"] for seed in c["seeds"]
            if not (out / f"{s}_{seed}.json").exists()]
    logging.info("%d cases to run (%d cached)", len(todo), len(c["scenarios"]) * len(c["seeds"]) - len(todo))
    if todo:
        with ProcessPoolExecutor(a.workers) as ex:
            for s, seed in ex.map(_run, todo):
                logging.info("saved %s seed %s", s, seed)
    rows, eff, meta = [], [], []
    for s in c["scenarios"]:
        for seed in c["seeds"]:
            d = json.loads((out / f"{s}_{seed}.json").read_text())
            rows += d["rows"]
            eff += d["effects"]
            meta.append(d["meta"])
    res = ROOT / "experiments" / "results"
    pd.DataFrame(rows).to_csv(res / f"interventions_{cfg['name']}_raw.csv", index=False)
    pd.DataFrame(eff).to_csv(res / f"effects_{cfg['name']}_raw.csv", index=False)
    pd.DataFrame(meta).to_csv(res / f"cases_{cfg['name']}_meta.csv", index=False)
    logging.info("merged %d intervention rows, %d effect rows", len(rows), len(eff))


if __name__ == "__main__":
    main()
