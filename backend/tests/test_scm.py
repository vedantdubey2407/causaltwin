"""Estimated SCM and interventions on it (engine side), plus the oracle comparison."""
import numpy as np
import pandas as pd
import pytest

from causaltwin.common.interventions import Intervention as Iv
from causaltwin.common.spec import Episode, ObservationalDataset
from causaltwin.engine.discovery import discover
from causaltwin.engine.graph_model import CausalGraph, DiscoveredEdge
from causaltwin.engine.observational import conditional_failure_rates
from causaltwin.engine.scm import FittedSCM
from causaltwin.evaluation.oracle import compare_interventions
from causaltwin.simulator.scenarios import generate
from causaltwin.simulator.system import RISK_EPISODE, build_spec


@pytest.fixture(autouse=True)
def _tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CAUSALTWIN_CACHE_DIR", str(tmp_path))


# ---------- small known linear system ----------

def _toy():
    rng = np.random.default_rng(0)
    n = 4000
    a, b, c = np.zeros(n), np.zeros(n), np.zeros(n)
    e = rng.standard_normal((n, 3))
    for t in range(1, n):
        a[t] = 0.7 * a[t - 1] + e[t, 0]
        b[t] = 0.5 * a[t - 1] + 0.2 * b[t - 1] + 0.5 * e[t, 1]
        c[t] = 0.8 * b[t] + 0.5 * e[t, 2]
    df = pd.DataFrame({"a": a, "b": b, "c": c})
    E = [DiscoveredEdge("a", "a", 1, "directed", 0, 0), DiscoveredEdge("a", "b", 1, "directed", 0, 0),
         DiscoveredEdge("b", "b", 1, "directed", 0, 0), DiscoveredEdge("b", "c", 0, "directed", 0, 0)]
    g = CausalGraph(["a", "b", "c"], E, "manual", 1, 0.01)
    spec = build_spec()
    return ObservationalDataset(df, spec, {}), g


TOY_EP = Episode(pre={}, during={}, burn_in=50, horizon=50)


def _sim_toy(scm, ivs=(), seed=0):
    return scm.simulate(TOY_EP, ivs, n_runs=50, seed=seed).states


def test_fitted_coefficients_match_a_known_linear_system():
    ds, g = _toy()
    scm = FittedSCM.fit(ds, g)
    b = dict(zip(["c"] + scm.nodes["b"].parents, scm.nodes["b"].coef))
    assert abs(b[("a", 1)] - 0.5) < 0.05 and abs(b[("b", 1)] - 0.2) < 0.05
    assert abs(scm.nodes["c"].coef[1] - 0.8) < 0.05
    assert scm.order.index("b") < scm.order.index("c")


def test_hard_do_holds_value_and_leaves_non_descendants_bitwise_unchanged():
    ds, g = _toy()
    scm = FittedSCM.fit(ds, g)
    base = _sim_toy(scm)
    do = _sim_toy(scm, [Iv("b", "set", 3.0)])
    assert np.all(do[:, 50:, 1] == 3.0)
    assert np.array_equal(base[:, :, 0], do[:, :, 0])         # 'a' is upstream: untouched
    assert abs(do[:, 50:, 2].mean() - 0.8 * 3.0 - scm.nodes["c"].coef[0]) < 0.15  # 'c' follows b


def test_soft_shift_on_fitted_model_does_not_compound():
    ds, g = _toy()
    scm = FittedSCM.fit(ds, g)
    base, do = _sim_toy(scm), _sim_toy(scm, [Iv("a", "shift", 1.0)])
    assert abs((do[:, 50:, 0] - base[:, 50:, 0]).mean() - 1.0) < 1e-9


def test_unknown_intervention_variable_rejected():
    ds, g = _toy()
    with pytest.raises(ValueError):
        _sim_toy(FittedSCM.fit(ds, g), [Iv("zzz", "set", 1)])


def test_unresolved_edges_are_not_used_and_are_reported():
    ds, g = _toy()
    g.edges.append(DiscoveredEdge("a", "c", 0, "undirected", 0, 0))
    scm = FittedSCM.fit(ds, g)
    assert ("a", 0) not in scm.nodes["c"].parents
    assert any("direction is unknown" in w for w in scm.warnings)


# ---------- on the simulator (dev seed 0, 10k steps) ----------

@pytest.fixture(scope="module")
def fitted():
    ds, gt = generate("clean", 10000, seed=0)
    return ds, gt, FittedSCM.fit(ds, discover(ds, "pcmci+", use_cache=False))


def test_forecast_drivers_reach_episode_levels(fitted):
    _, _, scm = fitted
    roll = scm.simulate(RISK_EPISODE, n_runs=200, seed=0)
    assert abs(roll.window("load")[:, 40:].mean() - 92) < 3
    assert abs(roll.window("ambient_temp")[:, 40:].mean() - 38) < 1.5


def test_symptom_intervention_has_exactly_zero_estimated_effect(fitted):
    _, _, scm = fitted
    a, _ = scm.failure_probability(RISK_EPISODE, [], 300, seed=1)
    b, _ = scm.failure_probability(RISK_EPISODE, [Iv("acoustic_emission", "set", 40)], 300, seed=1)
    assert a.p == b.p


def test_seeing_says_fan_is_bad_doing_says_lowering_it_does_not_help(fitted):
    ds, _, scm = fitted
    seen = conditional_failure_rates(ds).set_index("variable")
    assert seen.loc["fan_speed", "difference"] > 0.15                 # P(fail | fan high) >> P(fail | fan low)
    base, _ = scm.failure_probability(RISK_EPISODE, [], 300, seed=1)
    low_fan, _ = scm.failure_probability(RISK_EPISODE, [Iv("fan_speed", "shift", -30)], 300, seed=1)
    assert low_fan.p >= base.p                                        # P(fail | do(fan lower)) is not lower


def test_estimated_effects_rank_like_true_effects(fitted):
    _, gt, scm = fitted
    acts = [[Iv("pump_speed", "shift", 10)], [Iv("pump_speed", "shift", 20)], [Iv("load", "shift", -10)],
            [Iv("fan_speed", "shift", -30)], [Iv("acoustic_emission", "set", 40)]]
    _, s = compare_interventions(scm, gt.params, RISK_EPISODE, acts, n_runs=300, seed=1)
    assert s["rank_spearman"] > 0.8 and s["effect_sign_agreement"] >= 0.75
