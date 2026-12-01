"""Real-data showcase on NASA C-MAPSS FD001. Usage:
    python scripts/run_cmapss_showcase.py <folder containing train_FD001.txt> [n_boot]
Writes experiments/results/cmapss_fd001.json. The data files are not redistributed in this repository; download
CMAPSSData.zip from https://data.nasa.gov/docs/legacy/CMAPSSData.zip and unzip it."""
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from causaltwin.common.config import ROOT  # noqa: E402
from causaltwin.realdata.cmapss import showcase  # noqa: E402

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
t0 = time.time()
out = showcase(sys.argv[1], n_sub=int(sys.argv[2]) if len(sys.argv) > 2 else 20)
out["seconds"] = round(time.time() - t0, 1)
(ROOT / "experiments" / "results" / "cmapss_fd001.json").write_text(json.dumps(out, indent=1, default=float))
print(f"{out['engines']} engines, {out['cycles']} cycles; mean |corr| raw {out['mean_abs_corr']['raw']:.2f} -> "
      f"detrended {out['mean_abs_corr']['detrended']:.2f}; split-half {out['split_half']}; {out['seconds']} s")
for l in out["links"][:16]:
    print(f"  {l['key']:16s} lag {l['lag']} freq {l['frequency']:.2f} r={l['mean_strength']:+.2f} stable={l['stable']} both={l['in_both_halves']}")
for s_ in out["seeing"][:6]:
    print("  seeing", s_)
