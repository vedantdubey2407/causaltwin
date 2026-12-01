"""True lagged causal graph, derived from the structural-equation declarations."""
from __future__ import annotations

import networkx as nx

from .equations import NODES

Edge = tuple[str, str, int]  # (cause, effect, lag)


def true_edges(include_self_loops: bool = True) -> set[Edge]:
    return {(src, n.name, lag) for n in NODES for src, lag in n.parents
            if include_self_loops or src != n.name}


def summary_graph(include_self_loops: bool = False) -> nx.DiGraph:
    """Lag-collapsed graph: an edge X->Y if X causes Y at any lag."""
    g = nx.DiGraph()
    g.add_nodes_from(n.name for n in NODES)
    for src, dst, lag in true_edges(include_self_loops):
        if g.has_edge(src, dst):
            g[src][dst]["lags"].append(lag)
        else:
            g.add_edge(src, dst, lags=[lag])
    return g


def descendants(var: str) -> set[str]:
    return nx.descendants(summary_graph(), var)
