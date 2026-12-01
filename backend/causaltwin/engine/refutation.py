"""Effect check with DoWhy: backdoor-adjusted effect of a knob on a trip variable, the naive (unadjusted)
association for comparison, and refutation tests.

Set-up (time series -> tabular): one row per sampled minute t.
  treatment T  = knob value at t
  outcome   Y  = mean of the trip variable over minutes t+1 .. t+horizon
  adjust for W = the treatment's DISCOVERED causes at their lags (its parents in the graph)
If the discovered graph is right and there are no hidden common causes, the parents of the treatment
block every back-door path, so the adjusted slope is the causal effect (per unit of the knob) under a
linear model. Rows are taken every `every` minutes to reduce autocorrelation; refutation p-values still
assume roughly independent rows and should be read as indicative.

Refuters (DoWhy):
  placebo treatment   - permute T; a real effect should vanish
  random common cause - add a random covariate; the estimate should barely move
  data subset         - re-estimate on 80% subsets; the estimate should be stable
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

from causaltwin.common.spec import ObservationalDataset

from .graph_model import CausalGraph


def _table(dataset: ObservationalDataset, graph: CausalGraph, treatment: str, outcome: str, horizon: int,
           every: int) -> tuple[pd.DataFrame, list[str]]:
    df = dataset.df
    y = df[outcome][::-1].rolling(horizon, min_periods=horizon).mean()[::-1].shift(-1)
    cols = {"T": df[treatment], "Y": y}
    adj = []
    for x, lag in graph.parents(treatment):
        name = f"{x}_lag{lag}"
        cols[name] = df[x].shift(lag)
        adj.append(name)
    data = pd.DataFrame(cols).iloc[::every].dropna()
    return data, adj


def effect_check(dataset: ObservationalDataset, graph: CausalGraph, treatment: str, outcome: str,
                 horizon: int = 10, every: int = 5, n_sims: int = 20, seed: int = 0) -> dict:
    if treatment not in dataset.df or outcome not in dataset.df:
        raise ValueError(f"'{treatment}' or '{outcome}' is not an observed variable")
    logging.getLogger("dowhy").setLevel(logging.ERROR)
    from dowhy import CausalModel

    data, adj = _table(dataset, graph, treatment, outcome, horizon, every)
    if len(data) < 200:
        raise ValueError("Not enough complete rows for an effect check")
    np.random.seed(seed)
    naive = float(np.polyfit(data["T"], data["Y"], 1)[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CausalModel(data=data, treatment="T", outcome="Y", common_causes=adj or None)
        estimand = model.identify_effect(proceed_when_unidentifiable=True)
        est = model.estimate_effect(estimand, method_name="backdoor.linear_regression")
        effect = float(est.value)
        refs = {
            "placebo treatment": model.refute_estimate(estimand, est, method_name="placebo_treatment_refuter",
                                                       placebo_type="permute", num_simulations=n_sims),
            "random common cause": model.refute_estimate(estimand, est, method_name="random_common_cause",
                                                         num_simulations=n_sims),
            "data subset": model.refute_estimate(estimand, est, method_name="data_subset_refuter",
                                                 subset_fraction=0.8, num_simulations=n_sims),
        }
    scale = max(abs(effect), 1e-12)
    out = []
    for name, r in refs.items():
        new = float(r.new_effect)
        rel = abs(new - effect) / scale
        if name == "placebo treatment":
            passed, rule = abs(new) <= 0.2 * scale, "placebo effect within 20% of the real effect's size around zero"
        elif name == "random common cause":
            passed, rule = rel <= 0.1, "estimate moves by at most 10%"
        else:
            passed, rule = rel <= 0.2, "estimate moves by at most 20%"
        p = (r.refutation_result or {}).get("p_value") if isinstance(getattr(r, "refutation_result", None), dict) else None
        out.append({"test": name, "new_effect": new, "relative_change": rel, "p_value": None if p is None else float(p),
                    "passed": bool(passed), "rule": rule})
    return {
        "treatment": treatment, "outcome": outcome, "horizon_minutes": horizon, "rows": int(len(data)),
        "adjusted_for": [a.replace("_lag", " at lag ") for a in adj],
        "naive_effect": naive, "adjusted_effect": effect,
        "sign_flip": bool(np.sign(naive) != np.sign(effect) and abs(naive) > 1e-12),
        "refutations": out, "all_passed": all(r["passed"] for r in out),
        "interpretation": (f"Holding its discovered causes fixed, +1 unit of {treatment} changes the average {outcome} "
                           f"over the next {horizon} minutes by {effect:+.3g} (naive association: {naive:+.3g})."),
        "caveat": "Valid only if the discovered graph is right and nothing unobserved drives both. Rows are "
                  "autocorrelated, so p-values are indicative.",
    }
