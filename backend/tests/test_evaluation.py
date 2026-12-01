"""Evaluation code: summary arithmetic, limit checks, and an end-to-end smoke run of one case."""
import numpy as np
import pandas as pd
import pytest

from causaltwin.common.config import load_config
from causaltwin.common.interventions import Intervention as Iv
from causaltwin.evaluation.intervention_eval import _within_limits, evaluate_case, intervention_summary
from causaltwin.simulator.system import build_spec


def test_summary_recomputes_flags_from_probabilities():
    base = {"scenario": "s", "target": 0.2, "oracle_single_cost": 10.0, "constraint_violation": "False"}
    iv = pd.DataFrame([
        {**base, "seed": 1, "method": "No action", "true_p": 0.5, "true_hi": 0.55, "cost": 0},
        {**base, "seed": 2, "method": "No action", "true_p": 0.5, "true_hi": 0.55, "cost": 0},
        {**base, "seed": 1, "method": "m", "true_p": 0.1, "true_hi": 0.15, "cost": 20, "met_target": "1.0"},
        {**base, "seed": 2, "method": "m", "true_p": 0.7, "true_hi": 0.75, "cost": 10, "met_target": "True"},
    ])
    r = intervention_summary(iv).set_index("method").loc["m"]
    assert (r.n, r.met_target, r.worse_than_no_action, r.constraint_violations) == (2, 1, 1, 0)
    assert r.cost_ratio_when_met == 2.0 and r.true_p_mean == pytest.approx(0.4) and r.true_p_max == 0.7


def test_limit_check():
    spec = build_spec()
    levels = {"pump_speed": 60, "load": 92}
    assert _within_limits(spec, levels, [Iv("pump_speed", "shift", 30)])
    assert not _within_limits(spec, levels, [Iv("load", "shift", 10)])       # 102% load
    assert not _within_limits(spec, levels, [Iv("temperature", "shift", -5)])  # not a knob


def test_one_case_end_to_end_on_dev_config(tmp_path, monkeypatch):
    monkeypatch.setenv("CAUSALTWIN_CACHE_DIR", str(tmp_path))
    cfg = load_config("configs/dev.toml")
    cfg["interventions"] |= {"n_boot": 2, "n_runs_true": 100, "n_runs_est": 50}
    rows, eff, meta = evaluate_case("clean", 0, cfg)
    df = pd.DataFrame(rows)
    assert {"CausalTwin", "B1 what-if (all sensors)", "B2 SHAP (drivers)", "No action"} <= set(df.method)
    assert not df.constraint_violation.astype(bool).any()
    assert df.true_p.between(0, 1).all()
    assert len(eff) == 10 and all(0 <= e["boot_lo"] <= e["boot_hi"] <= 1 for e in eff)
    assert np.isfinite(meta["seconds"])
