"""Dynamic causal graph: is the system's causal structure still the same?

1. Sliding-window discovery: PCMCI+ on overlapping windows, so the graph can be watched over time.
2. Change detection (data only): using the parent sets of the full-data graph, refit every link's
   coefficient on the data before and after each candidate split point and compare them:
       z = |b_before - b_after| / sqrt(se_before^2 + se_after^2)
   The split is located where the combined evidence sum(z^2) over links that changed by at least
   `min_rel_change` is largest; it is declared a regime change only if some link there has z >=
   `z_threshold`. The threshold is strict (set on development seeds 0-4, where real shifts scored
   62-83 and saturation effects in an unchanged plant up to 14) because many links x many splits are
   tested, residuals are autocorrelated, and a linear fit's slope can drift with the operating range
   when a relationship saturates (e.g. the clipped fan controller) without any structural change.
3. Adaptation: if a change is found and enough post-change data exists, discovery and the structural
   model are re-run on the post-change segment only ("the plant as it is now").
The true regime-change time (known to the simulator) is never used here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from causaltwin.common.spec import ObservationalDataset

from .discovery import discover
from .graph_model import CausalGraph


@dataclass
class LinkChange:
    source: str
    target: str
    lag: int
    before: float
    after: float
    z: float

    @property
    def rel_change(self) -> float:
        return (self.after - self.before) / max(abs(self.before), 1e-9)


@dataclass
class ChangeReport:
    detected: bool
    change_at: int | None                 # row index (minutes) where the new regime starts
    links: list[LinkChange] = field(default_factory=list)
    score: float = 0.0                    # max z over links at the chosen split
    candidates: list[dict] = field(default_factory=list)  # evidence per tested split
    note: str = ""


def _segment(dataset: ObservationalDataset, start: int, end: int | None = None) -> ObservationalDataset:
    df = dataset.df.iloc[start:end]
    return ObservationalDataset(df.reset_index(drop=True), dataset.spec,
                                {**dataset.meta, "segment": [int(start), int(end if end is not None else len(dataset.df))]})


def _link_coefs(df: pd.DataFrame, graph: CausalGraph) -> dict[tuple[str, str, int], tuple[float, float]]:
    """OLS coefficient and standard error of every directed non-self link, using each node's parent set."""
    out = {}
    for y in graph.variables:
        parents = graph.parents(y)
        if not parents:
            continue
        cols = {f"{x}@{lag}": df[x].shift(lag) for x, lag in parents}
        d = pd.DataFrame({"__y": df[y], **cols}).dropna()
        if len(d) < 10 * (len(parents) + 1):
            continue
        X = np.column_stack([np.ones(len(d))] + [d[c].to_numpy() for c in cols])
        Y = d["__y"].to_numpy()
        beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
        r = Y - X @ beta
        s2 = float(r @ r) / max(len(Y) - X.shape[1], 1)
        try:
            se = np.sqrt(np.clip(np.diag(s2 * np.linalg.inv(X.T @ X)), 0, None))
        except np.linalg.LinAlgError:
            continue
        for k, (x, lag) in enumerate(parents):
            if x != y:
                out[(x, y, lag)] = (float(beta[k + 1]), float(se[k + 1]))
    return out


def detect_change(dataset: ObservationalDataset, graph: CausalGraph, step: int = 250, min_segment: int = 2000,
                  z_threshold: float = 25.0, min_rel_change: float = 0.3) -> ChangeReport:
    n = len(dataset.df)
    splits = list(range(min_segment, n - min_segment + 1, step))
    if not splits:
        return ChangeReport(False, None, note="Not enough data to test for a change.")
    best, cands = None, []
    for s in splits:
        a, b = _link_coefs(dataset.df.iloc[:s], graph), _link_coefs(dataset.df.iloc[s:], graph)
        links = []
        for k in a.keys() & b.keys():
            (b0, s0), (b1, s1) = a[k], b[k]
            z = abs(b0 - b1) / max(np.sqrt(s0 ** 2 + s1 ** 2), 1e-12)
            if abs(b1 - b0) >= min_rel_change * max(abs(b0), abs(b1), 1e-9):
                links.append(LinkChange(*k, b0, b1, float(z)))
        evidence = float(sum(lc.z ** 2 for lc in links))
        score = max((lc.z for lc in links), default=0.0)
        cands.append({"split": s, "score": score, "evidence": evidence})
        if best is None or evidence > best[3]:
            best = (s, score, sorted(links, key=lambda l: -l.z), evidence)
    s, score, links, _ = best
    if score < z_threshold:
        return ChangeReport(False, None, [], score, cands,
                            f"No link changed by at least {min_rel_change:.0%} with z >= {z_threshold:g}; the causal "
                            "structure looks stable over the history.")
    sig = [l for l in links if l.z >= z_threshold]
    return ChangeReport(True, s, sig, score, cands,
                        f"Evidence of a regime change around minute {s:,}: {len(sig)} link(s) changed strength.")


@dataclass
class WindowGraph:
    start: int
    end: int
    graph: CausalGraph


def sliding_graphs(dataset: ObservationalDataset, window: int = 2500, stride: int = 1250, tau_max: int = 2,
                   alpha: float = 0.01) -> list[WindowGraph]:
    n = len(dataset.df)
    starts = list(range(0, max(n - window, 0) + 1, stride))
    return [WindowGraph(s, s + window, discover(_segment(dataset, s, s + window), "pcmci+", tau_max=tau_max, alpha=alpha))
            for s in starts]


def edge_stability(windows: list[WindowGraph]) -> dict[str, float]:
    """Share of windows in which each directed link (lag-collapsed) was found."""
    counts: dict[str, int] = {}
    for w in windows:
        for s, t in {(a, b) for a, b, _ in w.graph.directed()}:
            counts[f"{s}->{t}"] = counts.get(f"{s}->{t}", 0) + 1
    return {k: v / len(windows) for k, v in sorted(counts.items(), key=lambda kv: -kv[1])} if windows else {}


def recent_segment(dataset: ObservationalDataset, report: ChangeReport, min_len: int = 2000,
                   buffer: int = 250) -> ObservationalDataset | None:
    """The data after a detected change (skipping a short transition buffer), if there is enough to learn from."""
    if not report.detected or report.change_at is None:
        return None
    start = report.change_at + buffer
    if len(dataset.df) - start < min_len:
        return None
    return _segment(dataset, start)


@dataclass
class Adaptation:
    report: ChangeReport
    dataset: ObservationalDataset          # data the model is fitted on (recent segment or full history)
    graph: CausalGraph
    adapted: bool


def adapt(dataset: ObservationalDataset, graph: CausalGraph, tau_max: int = 2, alpha: float = 0.01) -> Adaptation:
    """Test for a regime change; if one is found, re-discover the graph on the post-change data only."""
    report = detect_change(dataset, graph)
    recent = recent_segment(dataset, report)
    if recent is None:
        if report.detected:
            report.note += " Too little data since the change to re-learn the model; using the full history."
        return Adaptation(report, dataset, graph, False)
    return Adaptation(report, recent, discover(recent, "pcmci+", tau_max=tau_max, alpha=alpha), True)
