"""The only module that touches both systems: scores the engine's estimates against REAL
interventions in the ground-truth simulator. Never used by the engine itself."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from causaltwin.common.interventions import Intervention
from causaltwin.common.spec import Episode, SystemSpec
from causaltwin.engine.scm import FittedSCM
from causaltwin.simulator.equations import SimParams
from causaltwin.simulator.system import CoolingSystem, conditions


def true_failure(params: SimParams, spec: SystemSpec, episode: Episode, actions: Sequence[Intervention],
                 n_runs: int = 400, seed: int = 0, fouled: bool = False):
    """TRUE P(failure | do(actions)) in the ground-truth simulator. `fouled` = coolant line already fouled
    (the post-shift regime of the regime_shift scenario)."""
    sim = CoolingSystem(params)
    during = conditions(episode.during)
    if fouled:
        during.fouling_from = 0
    fe, _ = sim.failure_probability(spec, during, actions, n_runs=n_runs,
                                    burn_in=episode.burn_in, horizon=episode.horizon, seed=seed,
                                    pre_conditions=conditions(episode.pre))
    return fe


def label(actions: Sequence[Intervention]) -> str:
    return " + ".join(f"{a.variable} {a.kind} {a.value:+g}" for a in actions) or "no action"


def compare_interventions(scm: FittedSCM, params: SimParams, episode: Episode,
                          action_sets: Sequence[Sequence[Intervention]], n_runs: int = 400,
                          seed: int = 0) -> tuple[pd.DataFrame, dict]:
    rows = []
    base_true = true_failure(params, scm.spec, episode, [], n_runs, seed)
    base_est, _ = scm.failure_probability(episode, [], n_runs, seed)
    for acts in action_sets:
        tr = true_failure(params, scm.spec, episode, acts, n_runs, seed)
        es, _ = scm.failure_probability(episode, acts, n_runs, seed)
        rows.append({"action": label(acts), "true_p": tr.p, "true_lo": tr.ci_low, "true_hi": tr.ci_high,
                     "est_p": es.p, "est_lo": es.ci_low, "est_hi": es.ci_high,
                     "true_effect": tr.p - base_true.p, "est_effect": es.p - base_est.p})
    df = pd.DataFrame(rows)
    nontrivial = df["true_effect"].abs() > 0.02
    summary = {
        "p_mae": float((df.est_p - df.true_p).abs().mean()),
        "effect_mae": float((df.est_effect - df.true_effect).abs().mean()),
        "rank_spearman": float(spearmanr(df.est_p, df.true_p).statistic) if len(df) > 2 else float("nan"),
        "effect_sign_agreement": float((np.sign(df.est_effect[nontrivial]) ==
                                        np.sign(df.true_effect[nontrivial])).mean()) if nontrivial.any() else float("nan"),
    }
    return df, summary
