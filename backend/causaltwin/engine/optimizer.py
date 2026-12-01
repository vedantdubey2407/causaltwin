"""Minimum-cost intervention recommender.

    minimise  Cost(a) = sum_k cost_per_unit_k * |shift_k|
    s.t.      Q_q[ P(failure | do(a)) ] <= target       (q-quantile over bootstrap refits)
              a in the feasible grid (operating limits, at most `max_actions` knobs at once)

Search: exhaustive over a discretised grid of single- and multi-knob set-point shifts.
  Pass 1 screens every candidate with the main fitted model (one vectorised call).
  Pass 2 re-checks the cheapest promising candidates on bootstrap refits and applies the robust
  rule above. The result is the cheapest action WITHIN THIS GRID that passes the rule; it is not
  claimed to be globally optimal.
Uncertainty reported: bootstrap quantiles (parameter uncertainty for the discovered graph) and the
Monte Carlo interval. Neither covers structural error from links the discovery missed.
"""
from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field

import networkx as nx
import numpy as np

from causaltwin.common.interventions import Intervention
from causaltwin.common.spec import Episode, ObservationalDataset, SystemSpec

from .scm import FittedSCM


@dataclass
class OptimizerConfig:
    target: float = 0.10
    quantile: float = 0.9
    max_actions: int = 2
    max_shift_frac: float = 0.3        # largest shift per knob, as a fraction of its operating range
    knobs: tuple[str, ...] | None = None  # restrict to these actionable variables
    n_runs_screen: int = 100
    n_runs_check: int = 200
    n_boot: int = 10
    screen_margin: float = 0.10        # pass-1 candidates with point estimate <= target + margin go to pass 2
    combo_gain: float = 0.02           # a multi-knob action must beat each of its single-knob parts by this
    batch_check: int = 25
    max_checks: int = 100
    seed: int = 0


@dataclass
class ActionResult:
    actions: list[dict]
    cost: float
    p_point: float
    p_median: float
    p_upper: float                     # q-quantile over bootstrap refits
    mc_low: float
    mc_high: float
    passes: bool

    @property
    def label(self) -> str:
        return " + ".join(f"{a['variable']} {a['value']:+g}" for a in self.actions) or "no action"


@dataclass
class Recommendation:
    feasible: bool
    target: float
    before: ActionResult
    best: ActionResult | None
    alternatives: list[ActionResult]
    explanation: list[str]
    risk_by_trip: dict[str, float]
    n_candidates: int
    n_checked: int
    assumptions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("before", "best"):
            if d[k] is not None:
                d[k]["label"] = getattr(self, k).label
        for a, src in zip(d["alternatives"], self.alternatives):
            a["label"] = src.label
        return d


def current_levels(scm: FittedSCM, episode: Episode) -> dict[str, float]:
    return {v: episode.during.get(v, scm.obs_means[v]) for v in scm.names}


def grid_from_levels(spec: SystemSpec, levels: dict[str, float], cfg: OptimizerConfig,
                     available: set[str] | None = None) -> list[list[Intervention]]:
    """Discretised single- and multi-knob set-point shifts within operating limits. Shared by
    CausalTwin and the baselines so every method searches exactly the same action space."""
    per_knob: dict[str, list[float]] = {}
    for a in spec.actionable:
        if (available is not None and a.name not in available) or (cfg.knobs is not None and a.name not in cfg.knobs):
            continue
        span = cfg.max_shift_frac * (a.upper - a.lower)
        span = np.floor(span / a.step) * a.step
        shifts = [float(s) for s in np.arange(-span, span + a.step / 2, a.step) if abs(s) > 1e-9]
        cur = levels[a.name]
        per_knob[a.name] = [s for s in shifts if a.lower <= cur + s <= a.upper]
    knobs = sorted(per_knob)
    cands: list[list[Intervention]] = []
    for r in range(1, cfg.max_actions + 1):
        for combo in itertools.combinations(knobs, r):
            for values in itertools.product(*(per_knob[k] for k in combo)):
                cands.append([Intervention(k, "shift", v) for k, v in zip(combo, values)])
    return cands


def candidate_grid(scm: FittedSCM, episode: Episode, cfg: OptimizerConfig) -> list[list[Intervention]]:
    return grid_from_levels(scm.spec, current_levels(scm, episode), cfg, set(scm.names))


def cost_of(spec: SystemSpec, acts: list[Intervention]) -> float:
    unit = {a.name: a.cost_per_unit for a in spec.actionable}
    return float(sum(unit[i.variable] * abs(i.value) for i in acts))


def causal_paths(scm: FittedSCM, knob: str, max_len: int = 4) -> list[str]:
    """Paths in the DISCOVERED graph from a knob to the trip variables."""
    g = nx.DiGraph()
    g.add_edges_from((x, y) for y, n in scm.nodes.items() for x, _ in n.parents if x != y)
    out = []
    for r in scm.spec.trip_rules:
        if knob in g and r.variable in g:
            for path in nx.all_simple_paths(g, knob, r.variable, cutoff=max_len):
                out.append(" → ".join(path))
    return sorted(set(out), key=len)


def risk_breakdown(scm: FittedSCM, episode: Episode, actions: list[dict], n_runs: int = 200,
                   seed: int = 0) -> dict[str, float]:
    """Estimated share of runs in which each trip rule fires (rules can co-occur)."""
    acts = [Intervention(a["variable"], a["kind"], a["value"]) for a in actions]
    roll = scm.simulate(episode, acts, n_runs=n_runs, seed=seed)
    out = {}
    for r in scm.spec.trip_rules:
        x = roll.window(r.variable)
        hit = (x > r.limit) if r.direction == "above" else (x < r.limit)
        out[f"{r.variable} {'>' if r.direction == 'above' else '<'} {r.limit:g}"] = float(hit.any(axis=1).mean())
    return out


def _residual_notes(scm: FittedSCM, breakdown: dict[str, float]) -> list[str]:
    notes = []
    for r in scm.spec.trip_rules:
        key = f"{r.variable} {'>' if r.direction == 'above' else '<'} {r.limit:g}"
        causes = [x for x, _ in scm.nodes[r.variable].parents if x != r.variable]
        if breakdown.get(key, 0) > 0.02 and not causes:
            notes.append(f"Residual risk from '{key}' ({breakdown[key]:.0%}): the discovered graph has no causes for "
                         f"'{r.variable}', so the model treats these trips as uncontrollable. Slow cumulative "
                         "effects are a known blind spot of PCMCI at this sampling rate; this residual may be "
                         "overstated.")
    return notes


def recommend(scm: FittedSCM, dataset: ObservationalDataset, episode: Episode,
              cfg: OptimizerConfig | None = None, boots: list[FittedSCM] | None = None) -> Recommendation:
    cfg = cfg or OptimizerConfig()
    cands = candidate_grid(scm, episode, cfg)
    costs = np.array([cost_of(scm.spec, c) for c in cands])
    # pass 1: screen everything with the main model
    screen = scm.batch_failure(episode, [[]] + cands, n_runs=cfg.n_runs_screen, seed=cfg.seed)
    p_screen = np.array([f.p for f in screen[1:]])
    # drop dominated combinations: extra knobs must buy a real reduction over each part alone
    single_p = {(c[0].variable, c[0].value): p for c, p in zip(cands, p_screen) if len(c) == 1}
    keep = np.array([len(c) == 1 or p < min(single_p[(i.variable, i.value)] for i in c) - cfg.combo_gain
                     for c, p in zip(cands, p_screen)])
    boots = boots if boots is not None else scm.bootstrap(dataset, cfg.n_boot, seed=cfg.seed + 1000)

    def check(sets: list[list[Intervention]]) -> list[ActionResult]:
        main = scm.batch_failure(episode, sets, n_runs=cfg.n_runs_check, seed=cfg.seed + 1)
        P = np.array([[f.p for f in b.batch_failure(episode, sets, n_runs=cfg.n_runs_check, seed=cfg.seed + 1)]
                      for b in boots])
        res = []
        for k, acts in enumerate(sets):
            up = float(np.quantile(P[:, k], cfg.quantile))
            res.append(ActionResult([{"variable": i.variable, "kind": i.kind, "value": i.value} for i in acts],
                                    cost_of(scm.spec, acts), main[k].p, float(np.median(P[:, k])), up,
                                    main[k].ci_low, main[k].ci_high, up <= cfg.target))
        return res

    before = check([[]])[0]
    # pass 2: robust check of the cheapest promising candidates, in cost order
    order = [i for i in np.lexsort((p_screen, costs))
             if keep[i] and p_screen[i] <= cfg.target + cfg.screen_margin]
    checked: list[ActionResult] = []
    for start in range(0, min(len(order), cfg.max_checks), cfg.batch_check):
        batch = order[start:start + cfg.batch_check]
        checked += check([cands[i] for i in batch])
        if sum(r.passes for r in checked) >= 4:
            break
    passing = sorted([r for r in checked if r.passes], key=lambda r: (r.cost, r.p_upper))
    explanation, warnings = [], list(scm.warnings)
    assumptions = [
        "Effects are estimated from the discovered causal graph and a fitted model, not from the real system.",
        "Uncertainty = bootstrap refits (parameter uncertainty) + Monte Carlo; links missed by discovery are "
        "not covered.",
        f"Searched {len(cands)} single and up-to-{cfg.max_actions}-knob shifts on a grid; the result is the "
        "cheapest passing option within this grid, not a proven global optimum.",
    ]
    if passing:
        best, alts = passing[0], []
        seen = {tuple(sorted(a["variable"] for a in best.actions))}
        best_knobs = set(seen.pop())
        seen.add(tuple(sorted(best_knobs)))
        for r in passing[1:]:
            key = tuple(sorted(a["variable"] for a in r.actions))
            if key not in seen and not best_knobs <= set(key):  # not "the pick plus an extra tweak"
                alts.append(r)
                seen.add(key)
            if len(alts) == 3:
                break
        explanation.append(
            f"{best.label} is the cheapest searched option (cost {best.cost:.1f}) whose {cfg.quantile:.0%} "
            f"upper estimate of failure risk ({best.p_upper:.1%}) is within the {cfg.target:.0%} target; "
            f"without action the estimate is {before.p_median:.1%} (upper {before.p_upper:.1%}).")
        for a in best.actions:
            paths = causal_paths(scm, a["variable"])
            explanation.append(f"Why {a['variable']}: " + ("; ".join(paths[:3]) if paths else
                               "no directed path to a trip variable in the discovered graph."))
        breakdown = risk_breakdown(scm, episode, best.actions, seed=cfg.seed + 2)
        explanation += _residual_notes(scm, breakdown)
        assumptions.append(f"{int((~keep).sum())} multi-knob candidates were skipped because adding a knob "
                           f"did not lower the screened risk by at least {cfg.combo_gain:.0%}.")
        return Recommendation(True, cfg.target, before, best, alts, explanation, breakdown, len(cands),
                              len(checked), assumptions, warnings)
    pool = checked or check([cands[i] for i in np.argsort(p_screen)[:cfg.batch_check]])
    closest = min(pool, key=lambda r: (r.p_upper, r.cost))
    explanation.append(
        f"No searched option meets the {cfg.target:.0%} target at the {cfg.quantile:.0%} level. Lowest upper "
        f"risk found: {closest.label} at {closest.p_upper:.1%} (cost {closest.cost:.1f}). Consider a larger "
        "action range, more simultaneous actions, or a less strict target.")
    breakdown = risk_breakdown(scm, episode, closest.actions, seed=cfg.seed + 2)
    explanation += _residual_notes(scm, breakdown)
    return Recommendation(False, cfg.target, before, None, [closest], explanation, breakdown, len(cands),
                          len(checked), assumptions, warnings)
