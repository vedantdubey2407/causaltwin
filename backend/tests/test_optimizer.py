"""Minimum-cost intervention recommender: constraints, robustness rule, infeasibility, and a check of
the recommendation against the REAL simulator."""
import pytest

from causaltwin.common.interventions import Intervention as Iv
from causaltwin.engine.discovery import discover
from causaltwin.engine.optimizer import OptimizerConfig, candidate_grid, cost_of, current_levels, recommend
from causaltwin.engine.scm import FittedSCM
from causaltwin.evaluation.oracle import true_failure
from causaltwin.simulator.scenarios import generate
from causaltwin.simulator.system import RISK_EPISODE


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    import os
    os.environ["CAUSALTWIN_CACHE_DIR"] = str(tmp_path_factory.mktemp("cache"))
    ds, gt = generate("clean", 10000, seed=0)
    scm = FittedSCM.fit(ds, discover(ds, "pcmci+"))
    boots = scm.bootstrap(ds, 10, seed=1000)
    return ds, gt, scm, boots


@pytest.fixture(scope="module")
def rec20(setup):
    ds, _, scm, boots = setup
    return recommend(scm, ds, RISK_EPISODE, OptimizerConfig(target=0.20), boots=boots)


def test_grid_respects_operating_limits_and_action_count(setup):
    _, _, scm, _ = setup
    cfg = OptimizerConfig(max_actions=2)
    levels = current_levels(scm, RISK_EPISODE)
    limits = {a.name: (a.lower, a.upper) for a in scm.spec.actionable}
    actionable = set(limits)
    for c in candidate_grid(scm, RISK_EPISODE, cfg):
        assert 1 <= len(c) <= 2 and len({i.variable for i in c}) == len(c)
        for i in c:
            assert i.variable in actionable
            lo, hi = limits[i.variable]
            assert lo <= levels[i.variable] + i.value <= hi


def test_cost_is_per_unit_cost_times_absolute_change(setup):
    _, _, scm, _ = setup
    assert cost_of(scm.spec, [Iv("pump_speed", "shift", 20), Iv("load", "shift", -4)]) == 20 * 1.0 + 4 * 5.0


def test_recommendation_meets_target_under_robust_rule_and_is_cheapest_listed(rec20):
    assert rec20.feasible and rec20.best is not None
    assert rec20.best.p_upper <= 0.20 < rec20.before.p_upper
    assert all(a.cost >= rec20.best.cost for a in rec20.alternatives)
    best_knobs = {a["variable"] for a in rec20.best.actions}
    for alt in rec20.alternatives:  # alternatives are genuinely different, not "best + a tweak"
        assert not best_knobs <= {a["variable"] for a in alt.actions}
    assert any("not a proven global optimum" in s for s in rec20.assumptions)


def test_recommended_action_actually_works_in_the_true_simulator(setup, rec20):
    _, gt, scm, _ = setup
    acts = [Iv(a["variable"], a["kind"], a["value"]) for a in rec20.best.actions]
    assert true_failure(gt.params, scm.spec, RISK_EPISODE, acts, n_runs=400, seed=11).p <= 0.20


def test_explanation_names_a_causal_path_and_flags_uncontrollable_residual(rec20):
    text = " ".join(rec20.explanation)
    assert "→" in text
    assert set(rec20.risk_by_trip) == {"temperature > 80", "degradation > 0.5", "vibration > 12.5"}


def test_impossible_target_is_reported_as_infeasible(setup):
    ds, _, scm, boots = setup
    rec = recommend(scm, ds, RISK_EPISODE, OptimizerConfig(target=0.001), boots=boots)
    assert not rec.feasible and rec.best is None
    assert any("No searched option" in e for e in rec.explanation) and len(rec.alternatives) == 1


def test_restricting_knobs_restricts_actions(setup):
    ds, _, scm, boots = setup
    rec = recommend(scm, ds, RISK_EPISODE, OptimizerConfig(target=0.20, knobs=("lube_rate",)), boots=boots)
    for r in ([rec.best] if rec.best else []) + rec.alternatives:
        assert {a["variable"] for a in r.actions} <= {"lube_rate"}


# ---------- history calibration (dev seeds only) ----------

def test_history_calibration_is_one_sided_and_never_narrows_spread(setup, rec20):
    """Dev seed 0: the model already predicts MORE no-action risk than history, so no calibration."""
    assert rec20.calibration == (0.0, 1.0)
    assert any("History check passed" in e for e in rec20.explanation)


def test_history_calibration_raises_risk_when_model_is_too_optimistic(tmp_path, monkeypatch):
    """Dev seed 4 (clean): discovery misses a slow driver; history shows more failures than the model."""
    from causaltwin.engine.observational import history_severity
    monkeypatch.setenv("CAUSALTWIN_CACHE_DIR", str(tmp_path))
    ds, _ = generate("clean", 10000, seed=4)
    scm = FittedSCM.fit(ds, discover(ds, "pcmci+"))
    rec = recommend(scm, ds, RISK_EPISODE, OptimizerConfig(target=0.2, seed=4))
    a, b = rec.calibration
    assert b >= 1.0 and (a, b) != (0.0, 1.0)
    assert rec.history["calibrated_no_action"] > rec.history["model_no_action"]
    assert any("calibrated to history" in e for e in rec.explanation)
    hs = history_severity(ds, RISK_EPISODE.during, scm.obs_sd)
    assert abs(float((hs > 0).mean()) - rec.history["p"]) < 0.15  # severity and failure labels agree
