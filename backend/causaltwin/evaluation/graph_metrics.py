"""Score a discovered graph against the ground-truth graph (evaluation only).

Self-loops (a variable's own past) are excluded: they are trivially present in physical
systems and would inflate scores. Ground truth is restricted to OBSERVED variables; links
induced by a hidden confounder therefore count as false positives.

Levels:
  adjacency  unordered pairs {X, Y} linked at any lag (undirected edges count here)
  directed   ordered pairs X -> Y at any lag (undirected edges are neither TP nor FP here)
  lagged     exact (X, Y, lag) triples (directed edges only)
  SHD        structural Hamming distance on the lag-collapsed graph: per unordered pair, 1 if the
             predicted state (none / X->Y / Y->X / both / undirected) differs from the truth
"""
from __future__ import annotations

from causaltwin.engine.graph_model import CausalGraph

Edge = tuple[str, str, int]


def _prf(pred: set, true: set) -> tuple[float, float, float]:
    tp = len(pred & true)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(true) if true else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def _pair_state(directed: set[tuple[str, str]], undirected: set[frozenset], a: str, b: str) -> str:
    ab, ba = (a, b) in directed, (b, a) in directed
    if ab and ba:
        return "both"
    if ab:
        return "ab"
    if ba:
        return "ba"
    if frozenset((a, b)) in undirected:
        return "undirected"
    return "none"


def evaluate_graph(graph: CausalGraph, true_edges: set[Edge]) -> dict[str, float]:
    observed = set(graph.variables)
    truth = {(s, t, l) for s, t, l in true_edges if s != t and s in observed and t in observed}
    pred_dir = graph.directed(include_self=False)
    undirected = {frozenset((e.source, e.target)) for e in graph.unresolved()}

    true_sum = {(s, t) for s, t, _ in truth}
    pred_sum = {(s, t) for s, t, _ in pred_dir}
    true_adj = {frozenset(p) for p in true_sum}
    pred_adj = {frozenset(p) for p in pred_sum} | undirected

    ap, ar, af = _prf(pred_adj, true_adj)
    dp, dr, df = _prf(pred_sum, true_sum)
    lp, lr, lf = _prf(pred_dir, truth)

    shd = 0
    names = sorted(observed)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if _pair_state(pred_sum, undirected, a, b) != _pair_state(true_sum, set(), a, b):
                shd += 1

    found = pred_adj & true_adj
    oriented_right = sum(1 for p in found
                         if _pair_state(pred_sum, undirected, *sorted(p)) == _pair_state(true_sum, set(), *sorted(p)))
    return {
        "adj_precision": ap, "adj_recall": ar, "adj_f1": af,
        "dir_precision": dp, "dir_recall": dr, "dir_f1": df,
        "lag_precision": lp, "lag_recall": lr, "lag_f1": lf,
        "shd": float(shd),
        "orientation_accuracy": oriented_right / len(found) if found else 0.0,
        "n_true": float(len(true_sum)), "n_pred": float(len(pred_sum)), "n_undirected": float(len(undirected)),
    }
