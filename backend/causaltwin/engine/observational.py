"""SEEING (conditioning) in historical data: how often did a trip follow when X was high vs low?

This is P(failure | X = x), what a correlation-based system looks at. It mixes the effect of X
with everything that co-occurs with X (confounders, controllers reacting to the same condition,
symptoms of the same fault). Compare it with P(failure | do(X = x)) from the fitted SCM.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from causaltwin.common.spec import ObservationalDataset


def failure_labels(dataset: ObservationalDataset, horizon: int | None = None) -> pd.Series:
    """1 if any trip rule fires within the next `horizon` steps (NaN where the window is incomplete)."""
    h = horizon or dataset.spec.horizon_steps
    trip = pd.Series(dataset.spec.tripped(dataset.df).astype(float), index=dataset.df.index)
    future = trip[::-1].rolling(h, min_periods=h).max()[::-1].shift(-1)
    return future


def conditional_failure_rates(dataset: ObservationalDataset, horizon: int | None = None) -> pd.DataFrame:
    """Per variable: failure rate when it is in its top vs bottom quartile, and its correlation."""
    y = failure_labels(dataset, horizon)
    rows = []
    for v in dataset.df.columns:
        x = dataset.df[v]
        ok = x.notna() & y.notna()
        if ok.sum() < 100:
            continue
        lo, hi = x[ok].quantile([0.25, 0.75])
        r_lo = float(y[ok & (x <= lo)].mean())
        r_hi = float(y[ok & (x >= hi)].mean())
        rows.append({"variable": v, "p_fail_when_low": r_lo, "p_fail_when_high": r_hi,
                     "difference": r_hi - r_lo, "correlation": float(np.corrcoef(x[ok], y[ok])[0, 1])})
    return pd.DataFrame(rows).sort_values("correlation", ascending=False, key=np.abs).reset_index(drop=True)


def similar_conditions(dataset: ObservationalDataset, levels: dict[str, float], k: int = 300) -> pd.Index:
    """Rows whose exogenous drivers (the variables an episode forecasts) are closest to `levels`."""
    df = dataset.df
    keys = [v for v in levels if v in df.columns]
    if not keys:
        return df.index[-k:]
    z = sum(((df[v] - levels[v]) / df[v].std()) ** 2 for v in keys).dropna()
    return z.nsmallest(k).index


def history_risk(dataset: ObservationalDataset, levels: dict[str, float], horizon: int | None = None,
                 k: int = 300) -> dict:
    """Empirical P(failure within horizon) after historical states with similar driver levels.

    Because the drivers are exogenous and history follows the normal operating policy, this estimates the
    NO-ACTION risk without any causal model. Neighbouring rows are strongly autocorrelated, so the
    interval uses the number of separate historical episodes (runs of rows more than `horizon` apart) as
    the effective sample size.
    """
    from causaltwin.common.interventions import wilson_interval
    h = horizon or dataset.spec.horizon_steps
    y = failure_labels(dataset, h)
    idx = similar_conditions(dataset, levels, k)
    idx = idx[y.loc[idx].notna().to_numpy()]
    used = [v for v in levels if v in dataset.df.columns]
    if len(idx) == 0:
        return {"available": False, "reason": "no comparable history", "drivers_used": used}
    pos = np.sort(dataset.df.index.get_indexer(idx))
    n_eff = int(1 + np.sum(np.diff(pos) > h))
    p = float(y.loc[idx].mean())
    lo, hi = wilson_interval(int(round(p * n_eff)), n_eff)
    return {"available": True, "p": p, "ci_low": lo, "ci_high": hi, "n_rows": int(len(idx)), "n_episodes": n_eff,
            "drivers_used": used, "drivers_missing": [v for v in levels if v not in dataset.df.columns]}


def history_severity(dataset: ObservationalDataset, levels: dict[str, float], scale: dict[str, float],
                     horizon: int | None = None, k: int = 300) -> np.ndarray:
    """For historical moments with driver levels similar to `levels`: the worst approach to any trip limit
    over the following `horizon` steps, in sd units of each trip variable (> 0 means a trip followed).
    The empirical counterpart of the model's no-action severity distribution."""
    h = horizon or dataset.spec.horizon_steps
    df = dataset.df
    sev = None
    for r in dataset.spec.trip_rules:
        if r.variable not in df.columns:
            continue
        d = ((df[r.variable] - r.limit) if r.direction == "above" else (r.limit - df[r.variable])) / scale[r.variable]
        sev = d if sev is None else np.fmax(sev, d)
    if sev is None:
        return np.empty(0)
    future = sev[::-1].rolling(h, min_periods=h // 2).max()[::-1].shift(-1)
    idx = similar_conditions(dataset, levels, k)
    return future.loc[idx].dropna().to_numpy()
