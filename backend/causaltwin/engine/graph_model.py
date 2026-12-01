"""Discovered lagged causal graph, with honest representation of what is NOT identified.

Edge kinds:
  directed     cause -> effect (lagged edges are always directed: the future cannot cause the past)
  undirected   contemporaneous adjacency whose direction the data cannot decide (Markov equivalence)
  conflicting  contemporaneous adjacency where orientation rules disagreed
Undirected/conflicting edges are never silently turned into a direction.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

EdgeKind = Literal["directed", "undirected", "conflicting"]


@dataclass(frozen=True)
class DiscoveredEdge:
    source: str
    target: str
    lag: int
    kind: EdgeKind
    strength: float   # test statistic (partial correlation for ParCorr)
    p_value: float


@dataclass
class CausalGraph:
    variables: list[str]
    edges: list[DiscoveredEdge]
    method: str
    tau_max: int
    alpha: float
    warnings: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def directed(self, include_self: bool = False) -> set[tuple[str, str, int]]:
        return {(e.source, e.target, e.lag) for e in self.edges
                if e.kind == "directed" and (include_self or e.source != e.target)}

    def unresolved(self) -> list[DiscoveredEdge]:
        return [e for e in self.edges if e.kind != "directed"]

    def parents(self, var: str) -> list[tuple[str, int]]:
        """Directed parents (lag >= 0) of `var`, including its own lags."""
        return sorted({(e.source, e.lag) for e in self.edges if e.kind == "directed" and e.target == var},
                      key=lambda x: (x[1], x[0]))

    def to_dict(self) -> dict:
        return {"variables": self.variables, "edges": [asdict(e) for e in self.edges], "method": self.method,
                "tau_max": self.tau_max, "alpha": self.alpha, "warnings": self.warnings, "meta": self.meta}

    @classmethod
    def from_dict(cls, d: dict) -> "CausalGraph":
        return cls(d["variables"], [DiscoveredEdge(**e) for e in d["edges"]], d["method"], d["tau_max"],
                   d["alpha"], list(d.get("warnings", [])), dict(d.get("meta", {})))
