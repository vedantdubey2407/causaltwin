"""API endpoints, validation and error handling."""
import time

import pytest
from fastapi.testclient import TestClient

from causaltwin.api.main import app


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import os
    os.environ["CAUSALTWIN_CACHE_DIR"] = str(tmp_path_factory.mktemp("cache"))
    return TestClient(app)


@pytest.fixture(scope="module")
def ds(client):
    r = client.post("/api/simulator/generate", json={"scenario": "clean", "seed": 0, "n_steps": 10000})
    assert r.status_code == 200
    did = r.json()["dataset_id"]
    assert client.post("/api/causal/discover", json={"dataset_id": did}).status_code == 200
    return did


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["data_origin"] == "SIMULATED"


@pytest.mark.parametrize("body", [{"scenario": "nope"}, {"n_steps": 10}, {"seed": -1}, {"n_steps": "many"}])
def test_generate_rejects_invalid_input(client, body):
    assert client.post("/api/simulator/generate", json=body).status_code == 422


def test_status_and_series(client, ds):
    st = client.get("/api/simulator/status").json()
    assert ds in [d["dataset_id"] for d in st["datasets"]] and len(st["spec"]["actionable"]) == 4
    se = client.get("/api/simulator/series", params={"dataset_id": ds, "every": 10, "variables": "temperature,load"}).json()
    assert se["data_origin"] == "SIMULATED" and set(se["series"]) == {"temperature", "load"}
    assert len(se["t"]) == len(se["series"]["temperature"]) == 1000


def test_graph_keeps_engine_and_ground_truth_separate(client, ds):
    plain = client.get("/api/causal/graph", params={"dataset_id": ds}).json()
    assert "ground_truth" not in plain and len(plain["graph"]["edges"]) > 5
    full = client.get("/api/causal/graph", params={"dataset_id": ds, "include_truth": True}).json()
    assert "GROUND TRUTH" in full["ground_truth"]["label"] and full["ground_truth"]["metrics"]["dir_f1"] > 0.7
    assert plain["graph"] == full["graph"]


def test_unknown_dataset_is_404(client):
    assert client.get("/api/causal/graph", params={"dataset_id": "nope"}).status_code == 404


def test_simulate_requires_discovery_first(client):
    did = client.post("/api/simulator/generate", json={"n_steps": 2000, "seed": 3}).json()["dataset_id"]
    r = client.post("/api/intervention/simulate", json={"dataset_id": did, "actions": []})
    assert r.status_code == 400 and "discover" in r.json()["detail"]


@pytest.mark.parametrize("action,code", [({"variable": "warp_drive", "value": 1}, 400),
                                         ({"variable": "pump_speed", "kind": "teleport", "value": 1}, 422),
                                         ({"variable": "pump_speed", "value": "lots"}, 422)])
def test_simulate_rejects_bad_actions(client, ds, action, code):
    assert client.post("/api/intervention/simulate", json={"dataset_id": ds, "actions": [action]}).status_code == code


def test_simulate_symptom_sensor_has_no_estimated_effect(client, ds):
    r = client.post("/api/intervention/simulate", json={"dataset_id": ds, "uncertainty": False,
                                                        "actions": [{"variable": "acoustic_emission", "kind": "set",
                                                                     "value": 40}]}).json()
    assert r["estimate"]["risk_change"] == 0
    assert set(r["trajectories"]["variables"]) >= {"temperature", "degradation"}


def test_simulate_with_uncertainty_and_ground_truth_check(client, ds):
    r = client.post("/api/intervention/simulate", json={
        "dataset_id": ds, "actions": [{"variable": "pump_speed", "value": 20}], "verify_in_simulator": True}).json()
    c, g = r["calibrated"], r["ground_truth_check"]
    assert c["with_action"]["p10"] <= c["with_action"]["median"] <= c["with_action"]["p90"]
    assert c["with_action"]["median"] < c["no_action"]["median"] and g["with_action"]["p"] < g["no_action"]["p"]
    assert "GROUND TRUTH" in g["label"] and r["paths"]["pump_speed"]


def test_recommend_validates_knobs(client, ds):
    r = client.post("/api/intervention/recommend", json={"dataset_id": ds, "knobs": ["temperature"]})
    assert r.status_code == 400
    assert client.post("/api/intervention/recommend", json={"dataset_id": ds, "target": 1.5}).status_code == 422


def test_recommend_returns_cheapest_feasible_action(client, ds):
    r = client.post("/api/intervention/recommend", json={"dataset_id": ds, "target": 0.2,
                                                         "verify_in_simulator": True}).json()
    rec = r["recommendation"]
    assert rec["feasible"] and rec["best"]["p_upper"] <= 0.2 and rec["explanation"]
    truth = {x["action"]: x["p"] for x in r["ground_truth_check"]["results"]}
    assert truth[rec["best"]["label"]] <= 0.2


def test_observational_seeing_table(client, ds):
    rows = client.get("/api/causal/observational", params={"dataset_id": ds}).json()["rows"]
    fan = next(x for x in rows if x["variable"] == "fan_speed")
    assert fan["difference"] > 0.1


def test_evaluation_results_match_report(client):
    r = client.get("/api/evaluation/results", params={"config": "final"})
    assert r.status_code == 200
    head = {h["method"]: h for h in r.json()["headline"]}
    assert head["CausalTwin"]["cases"] == 140 and head["CausalTwin"]["met_target"] == 105
    assert client.get("/api/evaluation/results", params={"config": "bogus"}).status_code == 422


def test_compare_job_runs_and_reports_every_method(client, ds):
    job = client.post("/api/scenarios/compare", json={"dataset_id": ds, "target": 0.2, "n_runs_true": 100}).json()
    for _ in range(240):
        st = client.get(f"/api/jobs/{job['job_id']}").json()
        if st["status"] in ("done", "error"):
            break
        time.sleep(1)
    assert st["status"] == "done", st["error"]
    methods = {r["method"] for r in st["result"]["rows"]}
    assert {"CausalTwin", "B1 what-if (all sensors)", "B2 SHAP (drivers)", "No action"} <= methods
    assert client.get("/api/jobs/nope").status_code == 404


def test_dynamic_endpoint_reports_change_test_and_stability(client, ds):
    d = client.get("/api/causal/dynamic", params={"dataset_id": ds}).json()
    assert d["change"]["detected"] is False and d["stability"] and len(d["timeline"]) >= 3


def test_effect_check_endpoint(client, ds):
    r = client.post("/api/causal/effect-check", json={"dataset_id": ds, "treatment": "pump_speed", "outcome": "temperature"})
    assert r.status_code == 200 and r.json()["adjusted_effect"] < 0 and len(r.json()["refutations"]) == 3
    assert client.post("/api/causal/effect-check", json={"dataset_id": ds, "treatment": "warp"}).status_code == 400


def test_adaptive_discovery_on_regime_shift(client):
    did = client.post("/api/simulator/generate", json={"scenario": "regime_shift", "seed": 0}).json()["dataset_id"]
    r = client.post("/api/causal/discover", json={"dataset_id": did, "adaptive": True}).json()
    assert r["adapted"] and r["rows_used"] < 10000


def test_realdata_endpoint_serves_precomputed_showcase_or_404(client):
    from causaltwin.common.config import ROOT
    r = client.get("/api/evaluation/realdata")
    if (ROOT / "experiments" / "results" / "cmapss_fd001.json").exists():
        assert r.status_code == 200
        d = r.json()
        assert d["engines"] == 100 and all(0 <= l["frequency"] <= 1 for l in d["links"])
    else:
        assert r.status_code == 404


def test_cached_recommendation_equals_recomputed(client, ds, monkeypatch):
    body = {"dataset_id": ds, "target": 0.2, "max_actions": 1, "knobs": ["pump_speed"]}
    first = client.post("/api/intervention/recommend", json=body).json()["recommendation"]
    cached = client.post("/api/intervention/recommend", json=body)
    assert cached.json()["seconds"] < 1.0                     # served from the cache
    monkeypatch.setenv("CAUSALTWIN_NO_RESULT_CACHE", "1")
    fresh = client.post("/api/intervention/recommend", json=body).json()["recommendation"]
    assert cached.json()["recommendation"] == first == fresh  # deterministic: a cache hit changes nothing
