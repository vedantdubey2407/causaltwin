"""Causal discovery from OBSERVATIONAL data only.

Primary: PCMCI+ (Runge 2020, Tigramite) with the ParCorr (linear partial correlation) test.
  * Handles lagged and contemporaneous links; the momentary-conditional-independence step
    conditions on the past of both variables, which controls false positives caused by
    autocorrelation.
  * Assumptions: causal sufficiency (no unobserved common causes), causal stationarity within
    the analysed window, faithfulness, and (for ParCorr) approximately linear dependence
    with additive noise.
  * Direction: lagged links are oriented by time order. Contemporaneous links are oriented
    only where collider/orientation rules allow; otherwise reported as undirected.
  * Hidden confounders violate sufficiency and can create spurious links. Strong nonlinearity
    or clipping/saturation can hide links from a linear test.

Baseline: pairwise (bivariate) Granger causality, i.e. "X's past improves prediction of Y".
  It does not condition on other variables, so it reports predictiveness, not causation.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from causaltwin.common.spec import ObservationalDataset

from .graph_model import CausalGraph, DiscoveredEdge

log = logging.getLogger(__name__)
MISSING_FLAG = -9.99e9


def _cache_dir() -> Path:
    d = Path(os.environ.get("CAUSALTWIN_CACHE_DIR", ".cache")) / "discovery"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _key(df: pd.DataFrame, **params) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(list(df.columns)).encode())
    h.update(np.ascontiguousarray(df.to_numpy(dtype=float)).tobytes())
    h.update(json.dumps(params, sort_keys=True).encode())
    return h.hexdigest()[:24]


def _cached(fn):
    def wrapper(dataset: ObservationalDataset, *, use_cache: bool = True, **params) -> CausalGraph:
        key = _key(dataset.df, method=fn.__name__, **params)
        path = _cache_dir() / f"{key}.json"
        if use_cache and path.exists():
            g = CausalGraph.from_dict(json.loads(path.read_text()))
            g.meta["from_cache"] = True
            return g
        g = fn(dataset, **params)
        g.meta["from_cache"] = False
        if use_cache:
            path.write_text(json.dumps(g.to_dict()))
        return g
    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


def _common_warnings(df: pd.DataFrame) -> list[str]:
    w = []
    miss = df.isna().mean()
    if miss.max() > 0:
        w.append(f"Missing samples present (max {miss.max():.0%} in '{miss.idxmax()}'); rows with gaps are "
                 "excluded from the affected tests.")
    const = [c for c in df.columns if df[c].std(skipna=True) < 1e-9]
    if const:
        w.append(f"Constant variables cannot be analysed: {const}")
    return w


@_cached
def run_pcmciplus(dataset: ObservationalDataset, tau_max: int = 2, pc_alpha: float = 0.01) -> CausalGraph:
    """PCMCI+ with ParCorr on the observed columns of `dataset`."""
    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI

    df = dataset.df
    names = list(df.columns)
    data = df.to_numpy(dtype=float)
    has_nan = np.isnan(data).any()
    if has_nan:
        data = np.where(np.isnan(data), MISSING_FLAG, data)
    frame = pp.DataFrame(data, var_names=names, missing_flag=MISSING_FLAG if has_nan else None)
    pcmci = PCMCI(dataframe=frame, cond_ind_test=ParCorr(significance="analytic"), verbosity=0)
    res = pcmci.run_pcmciplus(tau_min=0, tau_max=tau_max, pc_alpha=pc_alpha)
    edges = edges_from_tigramite(names, res, tau_max)
    warnings = _common_warnings(df)
    unresolved = sum(e.kind != "directed" for e in edges)
    if unresolved:
        warnings.append(f"{unresolved} contemporaneous link(s) could not be oriented from observational "
                        "data alone; shown as undirected/conflicting.")
    warnings.append("Assumes no hidden common causes; a hidden confounder can produce spurious links.")
    return CausalGraph(names, edges, "pcmci+", tau_max, pc_alpha, warnings,
                       {"test": "ParCorr", "n_samples": int(len(df)), **dataset.meta})


@_cached
def run_granger(dataset: ObservationalDataset, tau_max: int = 2, alpha: float = 0.01) -> CausalGraph:
    """Pairwise Granger baseline: F-test of whether lags 1..tau_max of X improve an AR model of Y."""
    df = dataset.df
    names = list(df.columns)
    edges: list[DiscoveredEdge] = []
    for y in names:
        for x in names:
            if x == y:
                continue
            cols = {f"y{k}": df[y].shift(k) for k in range(tau_max + 1)}
            cols |= {f"x{k}": df[x].shift(k) for k in range(1, tau_max + 1)}
            d = pd.DataFrame(cols).dropna()
            if len(d) < 5 * (2 * tau_max + 2):
                continue
            Y = d["y0"].to_numpy()
            Xr = np.column_stack([np.ones(len(d))] + [d[f"y{k}"] for k in range(1, tau_max + 1)])
            Xu = np.column_stack([Xr] + [d[f"x{k}"] for k in range(1, tau_max + 1)])
            rss = lambda X: float(np.sum((Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]) ** 2))  # noqa: E731
            rss_r, rss_u = rss(Xr), rss(Xu)
            df1, df2 = tau_max, len(Y) - Xu.shape[1]
            F = ((rss_r - rss_u) / df1) / (rss_u / df2)
            p = float(stats.f.sf(F, df1, df2))
            if p < alpha:
                beta = np.linalg.lstsq(Xu, Y, rcond=None)[0][-tau_max:]
                lag = int(np.argmax(np.abs(beta))) + 1
                edges.append(DiscoveredEdge(x, y, lag, "directed", float(F), p))
    warnings = _common_warnings(df) + [
        "Granger causality measures predictive improvement between pairs only; it does not adjust for "
        "confounders or mediators and must not be read as interventional causation."]
    return CausalGraph(names, edges, "granger", tau_max, alpha, warnings,
                       {"n_samples": int(len(df)), **dataset.meta})


def edges_from_tigramite(names: list[str], res: dict, tau_max: int) -> list[DiscoveredEdge]:
    """Convert Tigramite's graph array into DiscoveredEdges, keeping undirected/conflicting links as such."""
    graph, val, pval = res["graph"], res["val_matrix"], res["p_matrix"]
    edges: list[DiscoveredEdge] = []
    n = len(names)
    for i in range(n):
        for j in range(n):
            for lag in range(tau_max + 1):
                g = graph[i, j, lag]
                if lag > 0 and g == "-->":
                    edges.append(DiscoveredEdge(names[i], names[j], lag, "directed",
                                                float(val[i, j, lag]), float(pval[i, j, lag])))
                elif lag == 0 and i != j:
                    if g == "-->":
                        edges.append(DiscoveredEdge(names[i], names[j], 0, "directed",
                                                    float(val[i, j, 0]), float(pval[i, j, 0])))
                    elif g in ("o-o", "x-x") and i < j:  # store once
                        kind = "undirected" if g == "o-o" else "conflicting"
                        edges.append(DiscoveredEdge(names[i], names[j], 0, kind,
                                                    float(val[i, j, 0]), float(pval[i, j, 0])))
    return edges


METHODS = {"pcmci+": run_pcmciplus, "granger": run_granger}


def discover(dataset: ObservationalDataset, method: str = "pcmci+", tau_max: int = 2, alpha: float = 0.01,
             use_cache: bool = True) -> CausalGraph:
    if method not in METHODS:
        raise ValueError(f"unknown discovery method {method!r}; choose from {sorted(METHODS)}")
    kw = {"pc_alpha": alpha} if method == "pcmci+" else {"alpha": alpha}
    log.info("discovery method=%s tau_max=%d alpha=%g n=%d", method, tau_max, alpha, len(dataset.df))
    return METHODS[method](dataset, use_cache=use_cache, tau_max=tau_max, **kw)
