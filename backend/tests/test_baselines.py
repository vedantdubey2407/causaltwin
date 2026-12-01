"""Baselines: XGBoost predictor, SHAP, and the association-based policies (same grid/costs/rule as CausalTwin)."""
import numpy as np
import pytest

from causaltwin.baselines.association_policy import current_state, predictor_whatif, shap_guided
from causaltwin.baselines.predictor import bootstrap_predictors, driver_features, train_predictor
from causaltwin.common.interventions import Intervention as Iv
from causaltwin.engine.optimizer import OptimizerConfig, cost_of, grid_from_levels
from causaltwin.evaluation.oracle import true_failure
from causaltwin.simulator.scenarios import generate
from causaltwin.simulator.system import RISK_EPISODE


@pytest.fixture(scope="module")
def data():
    return generate("clean", 10000, seed=0)


@pytest.fixture(scope="module")
def full(data):
    ds, _ = data
    return train_predictor(ds), bootstrap_predictors(ds, 5, seed=1)


@pytest.fixture(scope="module")
def drivers(data):
    ds, _ = data
    f = driver_features(ds)
    return train_predictor(ds, features=f), bootstrap_predictors(ds, 5, seed=1, features=f)


def test_predictor_is_a_real_predictor(full):
    main, _ = full
    assert main.metrics["holdout_auc"] > 0.65
    assert 0.02 < main.metrics["positive_rate"] < 0.3


def test_shap_contributions_add_up_to_the_prediction(data, full):
    ds, _ = data
    main, _ = full
    X = ds.df.dropna().iloc[:50]
    contrib = main.model.get_booster().predict(__import__("xgboost").DMatrix(X[main.features]), pred_contribs=True)
    logit = np.log(main.predict(X) / (1 - main.predict(X)))
    assert np.allclose(contrib.sum(axis=1), logit, atol=1e-4)


def test_driver_features_are_only_knobs_and_exogenous(data):
    ds, _ = data
    assert set(driver_features(ds)) == {"ambient_temp", "humidity", "load", "pump_speed", "lube_rate", "fan_speed"}


def test_current_state_matches_episode_conditions(data):
    ds, _ = data
    st = current_state(ds, RISK_EPISODE)
    assert abs(st["load"].mean() - 92) < 4 and abs(st["ambient_temp"].mean() - 38) < 3


@pytest.mark.parametrize("policy", [predictor_whatif, shap_guided])
def test_policies_search_the_same_action_space_with_the_same_costs(data, full, policy):
    ds, _ = data
    main, ens = full
    cfg = OptimizerConfig(target=0.2)
    ch = policy(main, ens, ds, RISK_EPISODE, cfg)
    levels = {v: RISK_EPISODE.during.get(v, float(ds.df[v].mean())) for v in ds.df.columns}
    grid = {tuple((i.variable, i.value) for i in c) for c in grid_from_levels(ds.spec, levels, cfg)}
    key = tuple((a["variable"], a["value"]) for a in ch.actions)
    assert key in grid
    assert ch.cost == pytest.approx(cost_of(ds.spec, [Iv(**a) for a in ch.actions]))


def test_shap_guided_moves_a_single_top_ranked_knob(data, drivers):
    ds, _ = data
    ch = shap_guided(*drivers, ds, RISK_EPISODE, OptimizerConfig(target=0.2))
    imp = ch.extra["shap_importance"]
    assert len(ch.actions) == 1 and ch.actions[0]["variable"] == max(imp, key=imp.get)


def test_documented_finding_driver_baseline_falls_for_the_fan_trap(data, drivers):
    """Dev seed 0: association says 'lower the fan'; doing it in the real system raises failure risk."""
    ds, gt = data
    ch = shap_guided(*drivers, ds, RISK_EPISODE, OptimizerConfig(target=0.2))
    assert ch.actions[0]["variable"] == "fan_speed" and ch.actions[0]["value"] < 0
    acts = [Iv(**a) for a in ch.actions]
    assert (true_failure(gt.params, ds.spec, RISK_EPISODE, acts, n_runs=400, seed=7).p >
            true_failure(gt.params, ds.spec, RISK_EPISODE, [], n_runs=400, seed=7).p)
