"""Head-to-head intervention evaluation: every method's chosen action is APPLIED in the ground-truth
simulator under the same episode, and scored there.

Methods (same action grid, costs, target and robust rule):
  CausalTwin                    discovered graph -> fitted SCM -> min-cost search, with history cross-check
  CausalTwin (no history check) ablation: the same without the history cross-check
  B1 what-if (all sensors)      XGBoost on all sensors, shift knob features, others held as observed
  B2 SHAP (all sensors)         top-|SHAP| actionable knob, smallest step meeting the target
  B1 what-if (drivers)          same, XGBoost on knobs + exogenous drivers only
  B2 SHAP (drivers)             same, drivers only
References: "No action", and "Oracle single knob" = cheapest single-knob grid action that TRULY meets the
target (found with the true simulator; unavailable to any method; a cost yardstick, not a competitor).

A method that finds nothing meeting its own rule still returns its closest action; that action is applied.
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from causaltwin.baselines.association_policy import predictor_whatif, shap_guided
from causaltwin.baselines.predictor import bootstrap_predictors, driver_features, train_predictor
from causaltwin.common.interventions import Intervention
from causaltwin.engine.discovery import discover
from causaltwin.engine.optimizer import OptimizerConfig, cost_of, grid_from_levels, recommend
from causaltwin.engine.scm import FittedSCM
from causaltwin.simulator.scenarios import generate
from causaltwin.simulator.system import RISK_EPISODE

from .oracle import label, true_failure

log = logging.getLogger(__name__)

EFFECT_ACTIONS = [
    [("pump_speed", "shift", 10)], [("pump_speed", "shift", 20)], [("load", "shift", -5)], [("load", "shift", -10)],
    [("lube_rate", "shift", 30)], [("fan_speed", "shift", -30)], [("fan_speed", "shift", 20)],
    [("acoustic_emission", "set", 40)], [("pump_speed", "shift", 10), ("lube_rate", "shift", 20)],
]


def _acts(dicts) -> list[Intervention]:
    return [Intervention(a["variable"], a["kind"], a["value"]) for a in dicts]


def _within_limits(spec, levels, acts) -> bool:
    lim = {a.name: (a.lower, a.upper) for a in spec.actionable}
    return all(i.variable in lim and lim[i.variable][0] - 1e-9 <= levels[i.variable] + i.value <= lim[i.variable][1] + 1e-9
               for i in acts)


def evaluate_case(scenario: str, seed: int, cfg: dict) -> tuple[list[dict], list[dict], dict]:
    c = cfg["interventions"]
    t0 = time.time()
    ds, gt = generate(scenario, c["n_steps"], seed=seed)
    fouled = gt.conditions.fouling_from is not None
    ep = RISK_EPISODE
    graph = discover(ds, "pcmci+", tau_max=cfg["discovery"]["tau_max"], alpha=cfg["discovery"]["alpha"])
    scm = FittedSCM.fit(ds, graph)
    boots = scm.bootstrap(ds, c["n_boot"], seed=seed + 1000)
    common = {"scenario": scenario, "seed": seed}
    truth = lambda acts: true_failure(gt.params, ds.spec, ep, acts, c["n_runs_true"], c["oracle_seed"], fouled)  # noqa: E731
    base = truth([])
    rows, full, drv = compare_methods(ds, gt, scm, boots, ep, c["targets"], c["n_boot"], c["n_runs_true"],
                                      c["oracle_seed"], seed)
    rows = [{**common, **r} for r in rows]

    # effect estimation accuracy on a fixed action set
    eff = []
    sets = [[Intervention(*a) for a in s] for s in EFFECT_ACTIONS if all(x[0] in scm.names for x in s)]
    est = [f.p for f in scm.batch_failure(ep, [[]] + sets, n_runs=c["n_runs_est"], seed=seed + 5)]
    P = np.array([[f.p for f in b.batch_failure(ep, [[]] + sets, n_runs=c["n_runs_est"], seed=seed + 5)] for b in boots])
    lo, hi = np.quantile(P, 0.05, axis=0), np.quantile(P, 0.95, axis=0)
    for k, s in enumerate([[]] + sets):
        tr = base if not s else truth(s)
        eff.append({**common, "action": label(s), "true_p": tr.p, "est_p": est[k], "boot_lo": lo[k], "boot_hi": hi[k],
                    "true_effect": tr.p - base.p, "est_effect": est[k] - est[0],
                    "covered": bool(lo[k] - 1e-9 <= tr.p <= hi[k] + 1e-9)})
    meta = {**common, "seconds": round(time.time() - t0, 1), "xgb_holdout_auc_all": full[0].metrics.get("holdout_auc"),
            "xgb_holdout_auc_drivers": drv[0].metrics.get("holdout_auc"), "n_edges": len(graph.directed()),
            "scm_warnings": " | ".join(scm.warnings)}
    log.info("%s seed=%s done in %.0fs", scenario, seed, meta["seconds"])
    return rows, eff, meta


def compare_methods(ds, gt, scm, boots, ep, targets, n_boot: int, n_runs_true: int, oracle_seed: int, seed: int,
                    oracle: bool = True):
    """Every method's chosen action for this dataset, applied in the ground-truth simulator.
    Returns (rows, all-sensor predictor pair, driver predictor pair)."""
    fouled = gt.conditions.fouling_from is not None
    full = train_predictor(ds), bootstrap_predictors(ds, n_boot, seed=seed + 1)
    f = driver_features(ds)
    drv = train_predictor(ds, features=f), bootstrap_predictors(ds, n_boot, seed=seed + 1, features=f)
    levels = {v: ep.during.get(v, float(ds.df[v].mean())) for v in ds.df.columns}
    levels_all = {**{v: float(gt.true_df[v].mean()) for v in gt.true_df.columns}, **ep.during}
    truth = lambda acts: true_failure(gt.params, ds.spec, ep, acts, n_runs_true, oracle_seed, fouled)  # noqa: E731
    base = truth([])
    rows: list[dict] = []

    # oracle single-knob reference (true simulator), shared across targets
    single = OptimizerConfig(max_actions=1)
    singles = grid_from_levels(ds.spec, levels_all, single) if oracle else []
    singles_true = [(s, truth(s)) for s in singles]

    for target in targets:
        ocfg = OptimizerConfig(target=target, n_boot=n_boot, seed=seed)
        choices = []
        rec = recommend(scm, ds, ep, ocfg, boots=boots)
        r = rec.best or rec.alternatives[0]
        choices.append(("CausalTwin", rec.feasible, r.actions, r.p_median, r.p_upper))
        rec0 = recommend(scm, ds, ep, OptimizerConfig(**{**ocfg.__dict__, "history_check": False}), boots=boots)
        r0 = rec0.best or rec0.alternatives[0]
        choices.append(("CausalTwin (no history check)", rec0.feasible, r0.actions, r0.p_median, r0.p_upper))
        for name, (main, ens) in (("all sensors", full), ("drivers", drv)):
            for pol, tag in ((predictor_whatif, "B1 what-if"), (shap_guided, "B2 SHAP")):
                ch = pol(main, ens, ds, ep, ocfg)
                choices.append((f"{tag} ({name})", ch.feasible, ch.actions, ch.p_after, ch.p_upper))
        ok = [(cost_of(ds.spec, s), s, t) for s, t in singles_true if t.p <= target]
        oracle_cost = min(ok, key=lambda x: (x[0], x[2].p))[0] if ok else float("nan")
        for method, feasible, actions, p_pred, p_up in choices:
            acts = _acts(actions)
            tr = truth(acts)
            cost = cost_of(ds.spec, acts)
            rows.append({"target": target, "method": method, "action": label(acts), "cost": cost,
                         "feasible_own_rule": feasible, "pred_p": p_pred, "pred_upper": p_up,
                         "true_p": tr.p, "true_lo": tr.ci_low, "true_hi": tr.ci_high,
                         "met_target": bool(tr.p <= target), "worse_than_no_action": bool(tr.p > base.ci_high),
                         "constraint_violation": bool(not _within_limits(ds.spec, levels, acts)),
                         "oracle_single_cost": oracle_cost, "cost_ratio_vs_oracle": cost / oracle_cost
                         if ok and oracle_cost > 0 else float("nan")})
        rows.append({"target": target, "method": "No action", "action": "no action", "cost": 0.0,
                     "true_p": base.p, "true_lo": base.ci_low, "true_hi": base.ci_high, "met_target": bool(base.p <= target),
                     "worse_than_no_action": False, "constraint_violation": False, "oracle_single_cost": oracle_cost})
        if ok:
            oc, os_, ot = min(ok, key=lambda x: (x[0], x[2].p))
            rows.append({"target": target, "method": "Oracle single knob", "action": label(os_),
                         "cost": oc, "true_p": ot.p, "true_lo": ot.ci_low, "true_hi": ot.ci_high, "met_target": True,
                         "worse_than_no_action": False, "constraint_violation": False, "oracle_single_cost": oc,
                         "cost_ratio_vs_oracle": 1.0})

    return rows, full, drv


def intervention_summary(iv: pd.DataFrame) -> pd.DataFrame:
    """Per scenario x target x method: how often the action truly met the target, harm, cost, cost ratio.
    Pass/fail flags are recomputed from the numeric probabilities (robust to how booleans were serialised)."""
    iv = iv.copy()
    iv["met"] = iv.true_p <= iv.target + 1e-12
    base = (iv[iv.method == "No action"].set_index(["scenario", "seed", "target"]).true_hi.rename("base_hi"))
    iv = iv.join(base, on=["scenario", "seed", "target"])
    iv["worse"] = (iv.true_p > iv.base_hi) & ~iv.method.isin(["No action", "Oracle single knob"])
    viol = iv.get("constraint_violation", pd.Series(False, index=iv.index))
    iv["viol"] = viol.map(lambda v: str(v).strip().lower() in ("1", "1.0", "true"))
    out = []
    for (scen, target, method), g in iv.groupby(["scenario", "target", "method"]):
        met = g[g.met]
        out.append({"scenario": scen, "target": target, "method": method, "n": len(g),
                    "met_target": int(g.met.sum()), "worse_than_no_action": int(g.worse.sum()),
                    "true_p_mean": g.true_p.mean(), "true_p_max": g.true_p.max(), "cost_mean": g.cost.mean(),
                    "cost_ratio_when_met": (met.cost / met.oracle_single_cost).median() if len(met) else np.nan,
                    "constraint_violations": int(g.viol.sum())})
    return pd.DataFrame(out)


HEADLINE_METHODS = ["CausalTwin", "CausalTwin (no history check)", "B1 what-if (all sensors)", "B2 SHAP (all sensors)",
                    "B1 what-if (drivers)", "B2 SHAP (drivers)", "Oracle single knob"]


def headline_table(iv: pd.DataFrame) -> pd.DataFrame:
    """Totals per method over all scenarios, seeds and targets (same definitions as intervention_summary)."""
    iv = iv.copy()
    iv["met"] = iv.true_p <= iv.target + 1e-12
    base = iv[iv.method == "No action"].set_index(["scenario", "seed", "target"]).true_hi.rename("base_hi")
    iv = iv.join(base, on=["scenario", "seed", "target"])
    iv["worse"] = iv.true_p > iv.base_hi
    out = []
    for m in HEADLINE_METHODS:
        g = iv[iv.method == m]
        if g.empty:
            continue
        met = g[g.met]
        out.append({"method": m, "cases": int(len(g)), "met_target": int(g.met.sum()), "met_rate": float(g.met.mean()),
                    "worse_than_no_action": None if m == "Oracle single knob" else int(g.worse.sum()),
                    "median_cost_ratio_when_met": float((met.cost / met.oracle_single_cost).median()) if len(met) else None,
                    "mean_cost": float(g.cost.mean())})
    return pd.DataFrame(out)
