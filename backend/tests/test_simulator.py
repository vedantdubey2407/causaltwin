"""Ground-truth simulator: equations, graph consistency, and real do() behaviour."""
import dataclasses

import numpy as np
import pytest

from causaltwin.common.interventions import Intervention as Iv
from causaltwin.common.spec import ObservationalDataset, SystemSpec
from causaltwin.simulator.equations import NODES, SimParams
from causaltwin.simulator.graph import descendants, summary_graph, true_edges
from causaltwin.simulator.scenarios import generate, scenario_params, SCENARIOS
from causaltwin.simulator.system import (INDEX, RISK_CONDITIONS, CoolingSystem, OperatingConditions,
                                         build_spec, observe)

SPEC = build_spec()
SIM = CoolingSystem()


def risk(ivs=(), n=300, seed=3):
    fe, res = SIM.failure_probability(SPEC, RISK_CONDITIONS, ivs, n_runs=n, seed=seed)
    return fe, res


# ---------- equations and graph ----------

def test_each_equation_reads_exactly_its_declared_parents():
    track: dict[str, set] = {}
    SIM.simulate(5, track=track)
    for n in NODES:
        assert track[n.name] == set(n.parents), n.name


def test_graph_encodes_the_designed_traps():
    g = summary_graph()
    assert g.has_edge("load", "temperature") and g.has_edge("load", "vibration")       # confounder
    assert g.has_edge("temperature", "fan_speed") and g.has_edge("fan_speed", "temperature")  # feedback
    for inert in ("acoustic_emission", "oil_temp", "coolant_pressure", "coolant_outlet_temp", "humidity",
                  "motor_current"):
        assert descendants(inert) == set(), inert
    assert ("pump_speed", "coolant_flow", 0) in true_edges()


def test_reproducible_for_a_seed_and_different_across_seeds():
    a = SIM.simulate(200, seed=1).states
    b = SIM.simulate(200, seed=1).states
    c = SIM.simulate(200, seed=2).states
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_clean_run_is_finite_and_within_bounds():
    _, gt = generate("clean", 2000, seed=0)
    df = gt.true_df
    assert np.isfinite(df.values).all()
    for n in NODES:
        assert df[n.name].between(*n.bounds).all(), n.name
    assert 20 < df["temperature"].mean() < 80


# ---------- real interventions ----------

def test_hard_intervention_replaces_equation_and_cuts_feedback():
    res = SIM.simulate(400, RISK_CONDITIONS, [Iv("fan_speed", "set", 80, start=100)], n_runs=2, seed=0)
    fan = res.states[:, 100:, INDEX["fan_speed"]]
    assert np.all(fan == 80)
    natural = SIM.simulate(400, RISK_CONDITIONS, n_runs=2, seed=0).states[:, 100:, INDEX["fan_speed"]]
    assert natural.std() > 1  # under the controller the fan moves with temperature


def test_non_descendants_are_bitwise_unchanged_descendants_change():
    base = SIM.simulate(300, n_runs=3, seed=5).states
    do = SIM.simulate(300, interventions=[Iv("pump_speed", "shift", 20, start=50)], n_runs=3, seed=5).states
    for v in ("ambient_temp", "humidity", "load", "lube_rate", "motor_current"):
        assert np.array_equal(base[:, :, INDEX[v]], do[:, :, INDEX[v]]), v
    for v in ("coolant_flow", "temperature", "fan_speed"):
        assert not np.allclose(base[:, 60:, INDEX[v]], do[:, 60:, INDEX[v]]), v


@pytest.mark.parametrize("sensor", ["acoustic_emission", "oil_temp", "coolant_pressure"])
def test_intervening_on_a_symptom_sensor_changes_nothing_else(sensor):
    base, rb = risk()
    fe, rd = risk([Iv(sensor, "set", 10)])
    assert fe.p == base.p
    others = [i for v, i in INDEX.items() if v != sensor]
    assert np.array_equal(rb.states[:, :, others], rd.states[:, :, others])


def test_soft_shift_moves_the_level_once_and_does_not_compound():
    base = SIM.simulate(600, n_runs=50, seed=2).states[:, 100:, INDEX["pump_speed"]]
    do = SIM.simulate(600, interventions=[Iv("pump_speed", "shift", 10, start=0)], n_runs=50, seed=2)
    shifted = do.states[:, 100:, INDEX["pump_speed"]]
    assert abs((shifted - base).mean() - 10) < 0.5


def test_causal_levers_reduce_failure_monotonically():
    p0 = risk()[0].p
    p10 = risk([Iv("pump_speed", "shift", 10)])[0].p
    p20 = risk([Iv("pump_speed", "shift", 20)])[0].p
    assert p0 > 0.4 and p20 < p10 < p0
    assert risk([Iv("load", "shift", -10)])[0].p < 0.05


def test_fan_trap_is_genuine():
    """Observationally fan speed rises with risk, yet lowering it truly increases failure."""
    _, gt = generate("clean", 3000, seed=0)
    assert gt.true_df["fan_speed"].corr(gt.true_df["temperature"]) > 0.5
    assert risk([Iv("fan_speed", "shift", -30)])[0].p > risk()[0].p + 0.1


def test_regime_shift_weakens_pump_to_flow_edge():
    _, gt = generate("regime_shift", 3000, seed=0)
    df, half = gt.true_df, 1500
    slope = lambda d: np.polyfit(d["pump_speed"], d["coolant_flow"], 1)[0]  # noqa: E731
    ratio = slope(df.iloc[half + 10:]) / slope(df.iloc[:half])
    assert 0.35 < ratio < 0.55


def test_unknown_intervention_variable_raises():
    with pytest.raises(ValueError):
        SIM.simulate(10, interventions=[Iv("not_a_var", "set", 1)])


# ---------- observation layer and data contract ----------

def test_observation_noise_missing_and_hidden_variables():
    res = SIM.simulate(2000, seed=0)
    obs = observe(res, rel_meas_noise=0.05, missing_rate=0.1, hide=("load",), seed=0)
    assert "load" not in obs.columns
    assert 0.08 < obs.isna().mean().mean() < 0.12
    assert not np.allclose(obs["temperature"].dropna(), res.frame().loc[obs["temperature"].notna(), "temperature"])


def test_engine_facing_objects_carry_no_causal_structure():
    ds, _ = generate("clean", 300, seed=0)
    assert isinstance(ds, ObservationalDataset)
    spec_fields = {f.name for f in dataclasses.fields(SystemSpec)}
    assert spec_fields == {"variables", "actionable", "trip_rules", "step_seconds", "horizon_steps"}
    assert not {"edges", "graph", "params", "parents"} & set(ds.meta)
    assert ds.meta["data_origin"] == "SIMULATED"


def test_hidden_confounder_scenario_hides_load_and_its_proxy():
    ds, _ = generate("hidden_confounder", 300, seed=0)
    assert {"load", "motor_current"}.isdisjoint(ds.df.columns)


def test_unseen_params_scenario_perturbs_physics():
    p = scenario_params(SCENARIOS["unseen_params"], seed=0)
    assert p != SimParams() and p.noise_scale == 1.0
