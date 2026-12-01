"""Graph-recovery evaluation. Usage: python scripts/run_discovery_eval.py [configs/eval.toml]

Writes experiments/results/discovery_<config>_raw.csv and discovery_<config>_summary.csv.
Data are SIMULATED; ground truth is used only for scoring.
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from causaltwin.common.config import ROOT, load_config  # noqa: E402
from causaltwin.evaluation.experiments import edge_error_table, run_discovery_experiment, summarise  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "configs/eval.toml")
raw = run_discovery_experiment(cfg)
out = ROOT / "experiments" / "results"
out.mkdir(parents=True, exist_ok=True)
raw.to_csv(out / f"discovery_{cfg['name']}_raw.csv", index=False)
edge_errors = edge_error_table(raw.attrs["edge_errors"])
edge_errors.to_csv(out / f"discovery_{cfg['name']}_edge_errors.csv", index=False)
summary = summarise(raw)
summary.to_csv(out / f"discovery_{cfg['name']}_summary.csv", index=False)
print(summary.to_string(index=False))
