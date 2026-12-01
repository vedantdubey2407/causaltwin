"""Real-data showcase: NASA C-MAPSS turbofan degradation data (FD001).

Source: A. Saxena and K. Goebel (2008), "Turbofan Engine Degradation Simulation Data Set", NASA Ames Prognostics
Data Repository. FD001: 100 engines run to failure, one operating condition, one fault mode (HPC degradation).
C-MAPSS is NASA's high-fidelity engine simulator; it is independent of this project and comes WITHOUT a causal
ground truth, so nothing here claims that a discovered link is correct. We report what was found and how stable it is.

Analysis choices (and why):
  * Constant channels in FD001 are dropped (no information).
  * Each engine carries a hidden, growing degradation state that drives every sensor: a hidden common cause
    (mean |correlation| between sensors 0.52). We remove each engine's smooth degradation trend (a quadratic in
    cycles, fitted per engine; no time-to-failure is used) and analyse the cycle-to-cycle variation that remains
    (mean |correlation| about 0.06). This conditions on the hidden trend if it is smooth; it cannot remove
    non-smooth hidden influences.
  * Engines are joined into one series with missing rows between them; Tigramite drops every sample whose lag window
    touches a missing value, so no link bridges two engines.
  * Compute: on this data PCMCI+ needs thousands of tests and grows combinatorially with sample size, so each run
    uses a random subsample of 30 engines, lag 1 cycle, alpha 0.001 and conditioning sets of at most 2 variables
    (documented bounds). A link's stability is the share of subsamples in which it appears; split-half agreement
    compares links found from engines 1-50 with those from 51-100.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from causaltwin.engine.discovery import edges_from_tigramite

# Column order from the data set's readme; sensor names from Table 2 of Saxena et al. (2008).
SENSORS = ["T2", "T24", "T30", "T50", "P2", "P15", "P30", "Nf", "Nc", "epr", "Ps30", "phi", "NRf", "NRc", "BPR",
           "farB", "htBleed", "Nf_dmd", "PCNfR_dmd", "W31", "W32"]
COLUMNS = ["unit", "cycle", "setting1", "setting2", "setting3"] + SENSORS
DESCRIPTIONS = {
    "T2": "Total temperature at fan inlet (°R)", "T24": "Total temperature at LPC outlet (°R)",
    "T30": "Total temperature at HPC outlet (°R)", "T50": "Total temperature at LPT outlet (°R)",
    "P2": "Pressure at fan inlet (psia)", "P15": "Total pressure in bypass duct (psia)",
    "P30": "Total pressure at HPC outlet (psia)", "Nf": "Physical fan speed (rpm)", "Nc": "Physical core speed (rpm)",
    "epr": "Engine pressure ratio", "Ps30": "Static pressure at HPC outlet (psia)",
    "phi": "Ratio of fuel flow to Ps30", "NRf": "Corrected fan speed (rpm)", "NRc": "Corrected core speed (rpm)",
    "BPR": "Bypass ratio", "farB": "Burner fuel-air ratio", "htBleed": "Bleed enthalpy",
    "Nf_dmd": "Demanded fan speed (rpm)", "PCNfR_dmd": "Demanded corrected fan speed (rpm)",
    "W31": "HPT coolant bleed (lbm/s)", "W32": "LPT coolant bleed (lbm/s)", "cycle": "Engine age (cycles); proxy for hidden degradation",
}
CITATION = ('A. Saxena and K. Goebel (2008). "Turbofan Engine Degradation Simulation Data Set", NASA Ames Prognostics '
            'Data Repository, NASA Ames Research Center, Moffett Field, CA.')


def load(path: str | Path, subset: str = "FD001") -> pd.DataFrame:
    f = Path(path) / f"train_{subset}.txt"
    df = pd.read_csv(f, sep=r"\s+", header=None, names=COLUMNS, engine="python")
    df["rul"] = df.groupby("unit").cycle.transform("max") - df.cycle  # remaining cycles (training set is run-to-failure)
    return df


def informative_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in SENSORS if df[c].std() > 1e-6]


def detrend(df: pd.DataFrame, cols: list[str], degree: int = 2) -> pd.DataFrame:
    """Remove each engine's smooth degradation trend (polynomial in cycles) from every sensor."""
    out = df[["unit", "cycle"]].copy()
    for c in cols:
        out[c] = df.groupby("unit", group_keys=False).apply(
            lambda g: g[c] - np.polyval(np.polyfit(g.cycle, g[c], degree), g.cycle))
    return out


MISSING = -9.99e9


def discover_fleet(dt: pd.DataFrame, cols: list[str], units, tau_max: int = 1, alpha: float = 0.001,
                   max_conds_dim: int = 2):
    """PCMCI+ (ParCorr) jointly over the given engines, joined with missing-value gaps."""
    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI

    gap = np.full((tau_max + 1, len(cols)), MISSING)
    x = np.vstack([np.vstack([dt[dt.unit == u][cols].to_numpy(float), gap]) for u in units])
    frame = pp.DataFrame(x, var_names=cols, missing_flag=MISSING)
    import logging
    import time
    t0 = time.time()
    res = PCMCI(dataframe=frame, cond_ind_test=ParCorr(significance="analytic"), verbosity=0) \
        .run_pcmciplus(tau_min=0, tau_max=tau_max, pc_alpha=alpha, max_conds_dim=max_conds_dim)
    edges = [e for e in edges_from_tigramite(cols, res, tau_max) if e.source != e.target]
    logging.getLogger(__name__).info("fleet run: %d engines, %d links, %.1fs", len(units), len(edges), time.time() - t0)
    return edges


def _key(e) -> str:
    """One key per (pair, direction-or-not, lag), so a link is counted at most once per discovery run."""
    pair = f"{e.source}->{e.target}" if e.kind == "directed" else "--".join(sorted((e.source, e.target)))
    return f"{pair}@{e.lag}"


def showcase(path: str | Path, n_sub: int = 20, sub_size: int = 30, seed: int = 0, tau_max: int = 1,
             alpha: float = 0.001, max_conds_dim: int = 2, stable_at: float = 0.6) -> dict:
    df = load(path)
    sensors = informative_columns(df)
    dt = detrend(df, sensors)
    units = sorted(df.unit.unique())
    rng = np.random.default_rng(seed)
    run = lambda us: discover_fleet(dt, sensors, us, tau_max, alpha, max_conds_dim)  # noqa: E731

    counts: dict[str, int] = {}
    stats: dict[str, list] = {}
    raw_runs: list[dict] = []
    for _ in range(n_sub):
        us = sorted(int(u) for u in rng.choice(units, size=sub_size, replace=False))
        found = {_key(e): e for e in run(us)}
        raw_runs.append({"group": "all", "units": us, "links": sorted(found)})
        for k, e in found.items():
            counts[k] = counts.get(k, 0) + 1
            stats.setdefault(k, []).append((e.source, e.target, e.lag, e.kind, e.strength))
    halves = []
    for name, part in (("first_half", units[: len(units) // 2]), ("second_half", units[len(units) // 2:])):
        c: dict[str, int] = {}
        for _ in range(n_sub // 2):
            us = sorted(int(u) for u in rng.choice(part, size=sub_size, replace=False))
            found = sorted({_key(e) for e in run(us)})
            raw_runs.append({"group": name, "units": us, "links": found})
            for k in found:
                c[k] = c.get(k, 0) + 1
        halves.append({k for k, v in c.items() if v / (n_sub // 2) >= stable_at})
    a, b = halves
    links = []
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
        s0 = stats[k]
        links.append({"key": k, "source": s0[0][0], "target": s0[0][1], "lag": int(s0[0][2]), "kind": s0[0][3],
                      "frequency": v / n_sub, "mean_strength": float(np.mean([x[4] for x in s0])),
                      "stable": v / n_sub >= stable_at, "in_both_halves": k in a and k in b})

    def corr(x, y):
        return float(np.corrcoef(x, y)[0, 1])

    # Remaining life is a straight line in cycles, so it is removed exactly by the per-engine trend:
    # only the raw correlation is informative here.
    seeing = sorted(({"sensor": c, "corr_with_remaining_life": corr(df[c], df.rul)} for c in sensors),
                    key=lambda r: -abs(r["corr_with_remaining_life"]))
    raw_c = np.abs(np.corrcoef(df[sensors].T.to_numpy()))[np.triu_indices(len(sensors), 1)]
    dt_c = np.abs(np.corrcoef(dt[sensors].T.to_numpy()))[np.triu_indices(len(sensors), 1)]
    return {
        "dataset": "NASA C-MAPSS FD001 (training set)", "citation": CITATION,
        "engines": len(units), "cycles": int(len(df)), "variables": sensors,
        "descriptions": {c: DESCRIPTIONS.get(c, c) for c in sensors},
        "dropped_constant": [c for c in SENSORS if c not in sensors],
        "settings": {"method": "PCMCI+ (ParCorr) on per-engine detrended data", "tau_max_cycles": tau_max,
                     "alpha": alpha, "max_conds_dim": max_conds_dim, "subsamples": n_sub,
                     "engines_per_subsample": sub_size, "stable_at": stable_at, "detrend": "quadratic in cycles, per engine"},
        "mean_abs_corr": {"raw": float(raw_c.mean()), "detrended": float(dt_c.mean())},
        "links": links,
        "runs": raw_runs,
        "split_half": {"stable_links_a": len(a), "stable_links_b": len(b), "shared": len(a & b),
                       "jaccard": len(a & b) / max(len(a | b), 1)},
        "seeing": sorted(seeing, key=lambda s: -abs(s["corr_with_remaining_life"])),
        "caveats": [
            "C-MAPSS is NASA simulator output with no published causal graph, so no link here is validated as causal.",
            "Every engine has a hidden degradation state that drives all sensors. Removing each engine's smooth trend "
            "accounts for it only if it is smooth; what remains is mostly cycle-to-cycle variation and measurement noise.",
            "Several stable links join channels that are related by definition (physical vs corrected speeds). Finding "
            "them is a sanity check, not a discovery.",
            "Computation was bounded (30-engine subsamples, conditioning sets of at most 2), which can leave extra links "
            "that larger conditioning sets would remove.",
            "Sensors predict remaining life strongly, but remaining life falls by one each cycle, so per-engine "
            "detrending removes that relationship completely. The prediction rides on the shared wear trend.",
            "FD001 has no operator set-points, so no intervention is recommended on this data.",
        ],
    }
