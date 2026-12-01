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
