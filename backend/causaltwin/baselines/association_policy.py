"""Baseline B: association-based intervention selection (NON-CAUSAL by design).

Both policies use the XGBoost predictor and the "current state" = historical rows whose exogenous
conditions resemble the episode (nearest neighbours on the forecast variables). They search the SAME
action grid, with the SAME costs, target and robust rule (q-quantile over a bootstrap ensemble) as
CausalTwin, so the comparison isolates one thing: conditioning on features vs. intervening.

B1 "predictor what-if": for an action, shift the knob features in those rows, hold every other
   feature fixed, and read the predicted risk. This is P(failure | X = x', rest as observed),
   a conditional, not P(failure | do(X = x')).
B2 "SHAP-guided": rank actionable knobs by mean |SHAP| in the current state, move the top-ranked knob
   in the direction its SHAP contribution says lowers risk, and take the smallest such step that B1's
   rule accepts. SHAP attributes the model's PREDICTION to features; it is not a causal effect.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from causaltwin.common.interventions import Intervention
from causaltwin.common.spec import Episode, ObservationalDataset
from causaltwin.engine.optimizer import OptimizerConfig, cost_of, grid_from_levels

from .predictor import FailurePredictor


@dataclass
class BaselineChoice:
    method: str
    feasible: bool
    actions: list[dict]
    cost: float
    p_before: float
    p_after: float           # point (main model)
    p_upper: float           # q-quantile over ensemble
    rationale: str
    extra: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return " + ".join(f"{a['variable']} {a['value']:+g}" for a in self.actions) or "no action"


def current_state(dataset: ObservationalDataset, episode: Episode, k: int = 300) -> pd.DataFrame:
    """Historical rows whose forecast drivers are closest to the episode's levels."""
    df = dataset.df.dropna()
    keys = [v for v in episode.during if v in df.columns]
    if not keys:
        return df.tail(k)
    z = sum(((df[v] - episode.during[v]) / df[v].std()) ** 2 for v in keys)
    return df.loc[z.nsmallest(k).index]


def _apply(state: pd.DataFrame, acts: list[Intervention], spec) -> pd.DataFrame:
    s = state.copy()
    lim = {a.name: (a.lower, a.upper) for a in spec.actionable}
    for i in acts:
        s[i.variable] = np.clip(s[i.variable] + i.value, *lim[i.variable])
    return s


def _risk(models: list[FailurePredictor], state: pd.DataFrame, cands: list[list[Intervention]], spec) -> np.ndarray:
    """Mean predicted risk over the state rows, per model and candidate -> (n_models, n_cands)."""
    blocks = [_apply(state, c, spec) for c in cands]
    big = pd.concat(blocks, ignore_index=True)
    out = np.empty((len(models), len(cands)))
    for m, model in enumerate(models):
        p = model.predict(big).reshape(len(cands), len(state))
        out[m] = p.mean(axis=1)
    return out


def predictor_whatif(main: FailurePredictor, ensemble: list[FailurePredictor], dataset: ObservationalDataset,
                     episode: Episode, cfg: OptimizerConfig | None = None) -> BaselineChoice:
    cfg = cfg or OptimizerConfig()
    state = current_state(dataset, episode)
    levels = {v: episode.during.get(v, float(dataset.df[v].mean())) for v in dataset.df.columns}
    cands = grid_from_levels(dataset.spec, levels, cfg, set(dataset.df.columns))
    p_main = _risk([main], state, [[]] + cands, dataset.spec)[0]
    p_ens = _risk(ensemble, state, [[]] + cands, dataset.spec)
    upper = np.quantile(p_ens, cfg.quantile, axis=0)
    costs = np.array([0.0] + [cost_of(dataset.spec, c) for c in cands])
    ok = [i for i in range(1, len(costs)) if upper[i] <= cfg.target]
    if ok:
        i = min(ok, key=lambda j: (costs[j], upper[j]))
        feasible = True
    else:
        i = int(np.argmin(upper[1:])) + 1
        feasible = False
    acts = cands[i - 1]
    return BaselineChoice("B1 predictor what-if", feasible,
                          [{"variable": a.variable, "kind": a.kind, "value": a.value} for a in acts],
                          float(costs[i]), float(p_main[0]), float(p_main[i]), float(upper[i]),
                          "Cheapest grid action whose predicted risk (features shifted, others held as observed) "
                          f"has {cfg.quantile:.0%} ensemble upper bound within target." if feasible else
                          "No grid action met the target; lowest predicted upper risk shown.")


def shap_guided(main: FailurePredictor, ensemble: list[FailurePredictor], dataset: ObservationalDataset,
                episode: Episode, cfg: OptimizerConfig | None = None) -> BaselineChoice:
    cfg = cfg or OptimizerConfig()
    state = current_state(dataset, episode)
    knobs = [a.name for a in dataset.spec.actionable if a.name in state.columns and
             (cfg.knobs is None or a.name in cfg.knobs)]
    sv = main.shap(state)
    importance = sv[knobs].abs().mean().sort_values(ascending=False)
    # direction: sign of the association between the knob's value and its SHAP contribution
    direction = {k: float(np.sign(np.corrcoef(state[k], sv[k])[0, 1])) if state[k].std() > 0 else 0.0
                 for k in knobs}
    levels = {v: episode.during.get(v, float(dataset.df[v].mean())) for v in dataset.df.columns}
    single = OptimizerConfig(**{**cfg.__dict__, "max_actions": 1})
    for knob in importance.index:
        if direction[knob] == 0:
            continue
        move = -direction[knob]  # SHAP says higher knob -> higher predicted risk => lower it
        steps = sorted([c for c in grid_from_levels(dataset.spec, levels, single, {knob})
                        if np.sign(c[0].value) == move], key=lambda c: abs(c[0].value))
        if not steps:
            continue
        p_main = _risk([main], state, [[]] + steps, dataset.spec)[0]
        upper = np.quantile(_risk(ensemble, state, [[]] + steps, dataset.spec), cfg.quantile, axis=0)
        for j, c in enumerate(steps, start=1):
            if upper[j] <= cfg.target:
                return BaselineChoice("B2 SHAP-guided", True, [{"variable": knob, "kind": "shift", "value": c[0].value}],
                                      cost_of(dataset.spec, c), float(p_main[0]), float(p_main[j]), float(upper[j]),
                                      f"'{knob}' has the largest mean |SHAP| among actionable features "
                                      f"({importance[knob]:.3f}); SHAP says {'lowering' if move < 0 else 'raising'} "
                                      "it lowers predicted risk; smallest step meeting the target.",
                                      {"shap_importance": importance.round(4).to_dict(), "direction": direction})
        # top knob cannot reach target: report its largest step (SHAP-guided policies commit to the top feature)
        j = len(steps)
        return BaselineChoice("B2 SHAP-guided", False, [{"variable": knob, "kind": "shift", "value": steps[-1][0].value}],
                              cost_of(dataset.spec, steps[-1]), float(p_main[0]), float(p_main[j]), float(upper[j]),
                              f"Top-SHAP knob '{knob}' cannot reach the target within its range; largest step shown.",
                              {"shap_importance": importance.round(4).to_dict(), "direction": direction})
    return BaselineChoice("B2 SHAP-guided", False, [], 0.0, float("nan"), float("nan"), float("nan"),
                          "No actionable feature has a usable SHAP direction.")
