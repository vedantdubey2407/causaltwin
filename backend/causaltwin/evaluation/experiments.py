"""Reproducible experiment runners. Each returns a DataFrame; scripts write it to experiments/results."""
from __future__ import annotations

import logging
import time

import pandas as pd

from causaltwin.engine.discovery import discover
from causaltwin.simulator.scenarios import generate

from .graph_metrics import evaluate_graph

log = logging.getLogger(__name__)


def run_discovery_experiment(cfg: dict, use_cache: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (one row per scenario/seed/method with metrics, one row per wrong edge)."""
    d = cfg["discovery"]
    rows, errors = [], []
    for scenario in d["scenarios"]:
        for seed in d["seeds"]:
            dataset, truth = generate(scenario, d["n_steps"], seed=seed)  # engine sees `dataset` only
            for method in d["methods"]:
                t0 = time.time()
                graph = discover(dataset, method, tau_max=d["tau_max"], alpha=d["alpha"], use_cache=use_cache)
                m = evaluate_graph(graph, truth.edges)
                rows.append({"config": cfg["name"], "scenario": scenario, "seed": seed, "method": method,
                             "seconds": round(time.time() - t0, 2), **m})
                obs = set(graph.variables)
                true_sum = {(s, t) for s, t, _ in truth.edges if s != t and s in obs and t in obs}
                pred_sum = {(s, t) for s, t, _ in graph.directed()}
                for kind, edges in (("missed", true_sum - pred_sum), ("spurious", pred_sum - true_sum)):
                    errors += [{"scenario": scenario, "method": method, "seed": seed, "error": kind,
                                "edge": f"{s} -> {t}"} for s, t in edges]
                log.info("%s seed=%s %s dir_f1=%.2f shd=%d", scenario, seed, method, m["dir_f1"], m["shd"])
    return pd.DataFrame(rows), pd.DataFrame(errors)


def edge_error_table(errors: pd.DataFrame) -> pd.DataFrame:
    """How many seeds each specific edge was missed / spuriously found in."""
    if errors.empty:
        return errors
    return (errors.groupby(["scenario", "method", "error", "edge"]).size().rename("n_seeds")
            .reset_index().sort_values(["scenario", "method", "error", "n_seeds"], ascending=[True, True, True, False]))


def summarise(df: pd.DataFrame, metrics=("adj_precision", "adj_recall", "dir_precision", "dir_recall",
                                         "dir_f1", "shd", "orientation_accuracy")) -> pd.DataFrame:
    g = df.groupby(["scenario", "method"])[list(metrics)]
    out = g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)
    return out.reset_index()
