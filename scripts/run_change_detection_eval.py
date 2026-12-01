"""Regime-change detection: detection rate on regime_shift, false-alarm rate elsewhere, location error.
Usage: python scripts/run_change_detection_eval.py [configs/change_detection.toml]. Data are SIMULATED."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import pandas as pd  # noqa: E402

from causaltwin.common.config import ROOT, load_config  # noqa: E402
from causaltwin.engine.discovery import discover  # noqa: E402
from causaltwin.engine.dynamic import detect_change  # noqa: E402
from causaltwin.simulator.scenarios import generate  # noqa: E402

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "configs/change_detection.toml")
d = cfg["detection"]
rows = []
for scen in d["scenarios"]:
    for seed in d["seeds"]:
        ds, gt = generate(scen, d["n_steps"], seed=seed)          # engine sees ds only
        rep = detect_change(ds, discover(ds, "pcmci+"))
        true_at = gt.conditions.fouling_from                       # evaluation only
        top = rep.links[0] if rep.links else None
        rows.append({"scenario": scen, "seed": seed, "true_change_at": true_at, "detected": rep.detected,
                     "detected_at": rep.change_at, "location_error": (rep.change_at - true_at) if rep.detected and true_at else None,
                     "max_z": round(rep.score, 1), "top_link": f"{top.source}->{top.target}" if top else None,
                     "top_before": top.before if top else None, "top_after": top.after if top else None})
        print(rows[-1], flush=True)
df = pd.DataFrame(rows)
out = ROOT / "experiments" / "results"
df.to_csv(out / f"change_detection_{cfg['name']}_raw.csv", index=False)
s = df.assign(shift=df.true_change_at.notna()).groupby("scenario").agg(
    cases=("seed", "size"), detected=("detected", "sum"), mean_abs_location_error=("location_error", lambda x: x.abs().mean()))
s.to_csv(out / f"change_detection_{cfg['name']}_summary.csv")
print(s.to_string())
