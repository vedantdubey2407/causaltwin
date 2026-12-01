"""Dynamic graph (regime-change detection, adaptation, stability) and the DoWhy effect check."""
import numpy as np
import pandas as pd
import pytest

from causaltwin.common.spec import ObservationalDataset
from causaltwin.engine.discovery import discover
from causaltwin.engine.dynamic import adapt, detect_change, edge_stability, sliding_graphs
from causaltwin.engine.graph_model import CausalGraph, DiscoveredEdge
from causaltwin.engine.refutation import effect_check
from causaltwin.simulator.scenarios import generate
from causaltwin.simulator.system import build_spec


@pytest.fixture(autouse=True)
def _tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CAUSALTWIN_CACHE_DIR", str(tmp_path))


def _ds(df):
    return ObservationalDataset(df, build_spec(), {})


def _linear(n=8000, change_at=None, seed=0):
    rng = np.random.default_rng(seed)
    x, y = np.zeros(n), np.zeros(n)
    for t in range(1, n):
        b = 0.8 if change_at is None or t < change_at else 0.3
        x[t] = 0.6 * x[t - 1] + rng.standard_normal()
        y[t] = b * x[t - 1] + 0.3 * y[t - 1] + 0.5 * rng.standard_normal()
    g = CausalGraph(["x", "y"], [DiscoveredEdge("x", "x", 1, "directed", 0, 0), DiscoveredEdge("y", "y", 1, "directed", 0, 0),
                                 DiscoveredEdge("x", "y", 1, "directed", 0, 0)], "manual", 1, 0.01)
    return _ds(pd.DataFrame({"x": x, "y": y})), g


def test_detects_a_known_change_in_link_strength_and_locates_it():
    ds, g = _linear(change_at=4000)
    r = detect_change(ds, g)
    assert r.detected and abs(r.change_at - 4000) <= 500
    top = r.links[0]
    assert (top.source, top.target) == ("x", "y") and top.before > 0.7 and top.after < 0.4


def test_no_change_means_no_alarm():
    ds, g = _linear(change_at=None)
    assert not detect_change(ds, g).detected


def test_simulator_regime_shift_detected_and_clean_not():
    ds, _ = generate("regime_shift", 10000, seed=0)
    r = detect_change(ds, discover(ds, "pcmci+"))
    assert r.detected and abs(r.change_at - 5000) <= 1500
    assert any((l.source, l.target) == ("pump_speed", "coolant_flow") and l.after < l.before for l in r.links)
    clean, _ = generate("clean", 10000, seed=0)
    assert not detect_change(clean, discover(clean, "pcmci+")).detected


def test_adaptation_uses_only_post_change_data():
    ds, g = _linear(change_at=4000)
    a = adapt(ds, g)
    assert a.adapted and len(a.dataset.df) < len(ds.df) - 4000 + 1


def test_sliding_windows_and_stability():
    ds, _ = generate("clean", 6000, seed=0)
    wins = sliding_graphs(ds, window=2500, stride=1250)
    assert len(wins) == 3
    st = edge_stability(wins)
    assert st and all(0 < v <= 1 for v in st.values())
    assert st.get("pump_speed->coolant_flow") == 1.0


def test_effect_check_recovers_a_known_confounded_effect():
    """Z drives X and Y; true effect of X on Y is +0.5; the naive slope is biased upward."""
    rng = np.random.default_rng(1)
    n = 6000
    z, x, y = np.zeros(n), np.zeros(n), np.zeros(n)
    for t in range(1, n):
        z[t] = 0.9 * z[t - 1] + rng.standard_normal()
        x[t] = 1.0 * z[t - 1] + 0.5 * rng.standard_normal()
        y[t] = 0.5 * x[t - 1] + 1.0 * z[t - 1] + 0.5 * rng.standard_normal()
    df = pd.DataFrame({"z": z, "x": x, "y": y})
    g = CausalGraph(["z", "x", "y"], [DiscoveredEdge("z", "z", 1, "directed", 0, 0), DiscoveredEdge("z", "x", 1, "directed", 0, 0),
                                      DiscoveredEdge("z", "y", 1, "directed", 0, 0), DiscoveredEdge("x", "y", 1, "directed", 0, 0)],
                    "manual", 1, 0.01)
    r = effect_check(_ds(df), g, "x", "y", horizon=1, every=2, n_sims=10)
    assert r["naive_effect"] > 0.9            # confounded
    assert abs(r["adjusted_effect"] - 0.5) < 0.1
    placebo = next(x for x in r["refutations"] if x["test"] == "placebo treatment")
    assert placebo["passed"]


def test_effect_check_on_simulator_explains_away_the_fan_association():
    ds, _ = generate("clean", 10000, seed=0)
    r = effect_check(ds, discover(ds, "pcmci+"), "fan_speed", "temperature", n_sims=10)
    assert r["naive_effect"] > 0.2 and abs(r["adjusted_effect"]) < 0.25 * r["naive_effect"]


def test_effect_check_rejects_unknown_variables():
    ds, g = _linear()
    with pytest.raises(ValueError):
        effect_check(ds, g, "warp", "y")
