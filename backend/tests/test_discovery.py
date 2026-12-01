"""Causal discovery and graph-recovery evaluation."""
import numpy as np
import pandas as pd
import pytest

from causaltwin.common.spec import ObservationalDataset
from causaltwin.engine.discovery import discover
from causaltwin.engine.graph_model import CausalGraph, DiscoveredEdge
from causaltwin.evaluation.graph_metrics import evaluate_graph
from causaltwin.simulator.scenarios import generate
from causaltwin.simulator.system import build_spec


@pytest.fixture(autouse=True)
def _tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CAUSALTWIN_CACHE_DIR", str(tmp_path))


def _ds(df: pd.DataFrame) -> ObservationalDataset:
    return ObservationalDataset(df, build_spec(), {"scenario": "unit-test"})


def _graph(variables, directed=(), undirected=()):
    e = [DiscoveredEdge(s, t, l, "directed", 0.5, 0.0) for s, t, l in directed]
    e += [DiscoveredEdge(s, t, 0, "undirected", 0.5, 0.0) for s, t in undirected]
    return CausalGraph(list(variables), e, "test", 2, 0.01)


# ---------- metrics ----------

TRUE = {("a", "b", 1), ("b", "c", 0), ("a", "a", 1)}


def test_perfect_graph_scores_perfectly_and_ignores_self_loops():
    m = evaluate_graph(_graph("abc", [("a", "b", 1), ("b", "c", 0)]), TRUE)
    assert m["dir_f1"] == m["adj_f1"] == m["lag_f1"] == 1.0 and m["shd"] == 0


def test_reversed_edge_costs_one_shd_and_direction_not_adjacency():
    m = evaluate_graph(_graph("abc", [("a", "b", 1), ("c", "b", 0)]), TRUE)
    assert m["shd"] == 1 and m["adj_recall"] == 1.0 and m["dir_recall"] == 0.5


def test_undirected_edge_counts_for_adjacency_only():
    m = evaluate_graph(_graph("abc", [("a", "b", 1)], [("b", "c")]), TRUE)
    assert m["adj_recall"] == 1.0 and m["dir_recall"] == 0.5 and m["dir_precision"] == 1.0 and m["shd"] == 1


def test_truth_restricted_to_observed_variables():
    m = evaluate_graph(_graph("ab", [("a", "b", 1)]), TRUE)  # 'c' hidden
    assert m["dir_recall"] == 1.0 and m["n_true"] == 1


def test_wrong_lag_is_right_at_summary_level_only():
    m = evaluate_graph(_graph("abc", [("a", "b", 2), ("b", "c", 0)]), TRUE)
    assert m["dir_f1"] == 1.0 and m["lag_recall"] == 0.5


# ---------- PCMCI+ on known small systems ----------

def test_pcmciplus_recovers_a_known_linear_var():
    rng = np.random.default_rng(1)
    n = 2000
    x, y, z, w = (np.zeros(n) for _ in range(4))
    e = rng.standard_normal((n, 4))
    for t in range(1, n):
        x[t] = 0.5 * x[t - 1] + e[t, 0]
        y[t] = 0.6 * x[t - 1] + 0.3 * y[t - 1] + e[t, 1]
        z[t] = 0.6 * y[t - 1] + e[t, 2]
        w[t] = 0.4 * w[t - 1] + e[t, 3]
    g = discover(_ds(pd.DataFrame({"x": x, "y": y, "z": z, "w": w})), "pcmci+")
    assert g.directed() == {("x", "y", 1), ("y", "z", 1)}


def test_unidentifiable_contemporaneous_direction_is_reported_undirected():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(2000)
    y = 0.8 * x + rng.standard_normal(2000)
    g = discover(_ds(pd.DataFrame({"x": x, "y": y})), "pcmci+")
    assert g.directed() == set()
    assert [(e.kind, e.lag) for e in g.unresolved()] == [("undirected", 0)]
    assert any("could not be oriented" in w for w in g.warnings)


# ---------- on the simulator (dev seed 0) ----------

@pytest.fixture(scope="module")
def clean():
    return generate("clean", 3000, seed=0)


def test_pcmciplus_beats_granger_on_clean_simulated_data(clean, tmp_path):
    ds, gt = clean
    pc = evaluate_graph(discover(ds, "pcmci+"), gt.edges)
    gr = evaluate_graph(discover(ds, "granger"), gt.edges)
    assert pc["dir_precision"] >= 0.85 and pc["shd"] <= 8
    assert gr["dir_precision"] < 0.4 and gr["shd"] > 3 * pc["shd"]


def test_pcmciplus_does_not_fall_for_the_fan_or_symptom_proxies(clean):
    ds, _ = clean
    d = discover(ds, "pcmci+").directed()
    effects_of = lambda v: {t for s, t, _ in d if s == v}  # noqa: E731
    assert "degradation" not in effects_of("fan_speed")
    for symptom in ("acoustic_emission", "oil_temp", "coolant_pressure"):
        assert effects_of(symptom) == set(), symptom


def test_cache_returns_identical_graph(clean):
    ds, _ = clean
    a = discover(ds, "pcmci+")
    b = discover(ds, "pcmci+")
    assert not a.meta["from_cache"] and b.meta["from_cache"]
    assert a.edges == b.edges


def test_missing_data_is_handled_and_flagged():
    ds, _ = generate("missing_data", 1500, seed=0)
    g = discover(ds, "pcmci+")
    assert len(g.directed()) > 5
    assert any("Missing samples" in w for w in g.warnings)


def test_unknown_method_rejected(clean):
    with pytest.raises(ValueError):
        discover(clean[0], "magic")
