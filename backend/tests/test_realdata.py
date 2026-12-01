"""Real-data pipeline (C-MAPSS format) on a small synthetic fleet: parsing, detrending, no cross-engine links."""
import numpy as np
import pytest

from causaltwin.realdata.cmapss import COLUMNS, SENSORS, detrend, discover_fleet, informative_columns, load


@pytest.fixture
def fleet(tmp_path):
    """12 engines, 21 sensors (some constant), a shared degradation trend, and one real link: T24(t-1) -> T30(t)."""
    rng = np.random.default_rng(0)
    rows = []
    for u in range(1, 13):
        n = int(rng.integers(150, 220))
        wear = np.linspace(0, 1, n) ** 2 * rng.uniform(0.5, 1.5)
        base = {s: rng.standard_normal(n) for s in SENSORS}
        x = {s: 0.0 * base[s] + 100.0 for s in SENSORS}           # constant channels by default
        for s in ("T24", "T30", "T50", "Ps30", "phi"):
            x[s] = 500 + 5 * wear + base[s]
        x["T30"] = x["T30"] + 0.8 * np.r_[0, base["T24"][:-1]]   # T24 at t-1 drives T30 at t
        for t in range(n):
            rows.append([u, t + 1, 0.0, 0.0, 100.0] + [x[s][t] for s in SENSORS])
    np.savetxt(tmp_path / "train_FD001.txt", np.array(rows), fmt="%.5f")
    return tmp_path


def test_load_adds_remaining_life_and_finds_informative_channels(fleet):
    df = load(fleet)
    assert list(df.columns[: len(COLUMNS)]) == COLUMNS
    last = df.groupby("unit").tail(1)
    assert (last.rul == 0).all()
    assert set(informative_columns(df)) == {"T24", "T30", "T50", "Ps30", "phi"}


def test_detrending_removes_the_shared_wear(fleet):
    df = load(fleet)
    s = informative_columns(df)
    raw = np.abs(np.corrcoef(df[s].T.to_numpy()))[np.triu_indices(len(s), 1)].mean()
    dt = detrend(df, s)
    after = np.abs(np.corrcoef(dt[s].T.to_numpy()))[np.triu_indices(len(s), 1)].mean()
    assert raw > 0.3 and after < 0.15


def test_fleet_discovery_finds_the_real_link_and_no_wear_artifacts(fleet):
    df = load(fleet)
    s = informative_columns(df)
    edges = discover_fleet(detrend(df, s), s, sorted(df.unit.unique()))
    keys = {(e.source, e.target, e.lag) for e in edges if e.kind == "directed"}
    assert ("T24", "T30", 1) in keys
    assert len(edges) <= 3          # the shared wear trend does not create links once removed
