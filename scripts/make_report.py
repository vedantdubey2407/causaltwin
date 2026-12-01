"""Builds experiments/results/REPORT.md and figures from the CSVs written by the evaluation scripts.
Every number in the report is computed here from those CSVs. Usage: python scripts/make_report.py [eval]"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from causaltwin.evaluation.intervention_eval import intervention_summary  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
FIG = RES / "figures"  # per-config subfolder set in main()
NAME = sys.argv[1] if len(sys.argv) > 1 else "eval"
METHODS = ["CausalTwin", "CausalTwin (no history check)", "B1 what-if (all sensors)", "B2 SHAP (all sensors)", "B1 what-if (drivers)",
           "B2 SHAP (drivers)", "No action", "Oracle single knob"]
SCEN = ["clean", "unseen_params", "missing_data", "high_noise", "hidden_confounder", "regime_shift",
        "strong_nonlinearity"]
BLUE, GRAY, TEXT, SUB = "#257de0", "#b4b4b4", "#1f1f1f", "#6b6b6b"


def fmt(x, pct=True, nd=1):
    if pd.isna(x):
        return "–"
    return f"{100 * x:.{nd}f}%" if pct else f"{x:.{nd}f}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#d0d0d0")
    ax.tick_params(colors=SUB, length=0)
    ax.grid(axis="x", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)


def fig_clean(iv: pd.DataFrame, target: float):
    """Two panels sharing the method axis: TRUE risk after the action, and the action's cost."""
    g = iv[(iv.scenario == "clean") & (iv.target == target)]
    order = [m for m in METHODS if m in set(g.method)]
    risk = g.groupby("method").true_p.agg(["mean", "min", "max"]).reindex(order)
    cost = g.groupby("method").cost.agg(["mean", "min", "max"]).reindex(order)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150, sharey=True, gridspec_kw={"wspace": 0.08})
    y = np.arange(len(order))[::-1]
    colors = [BLUE if m == "CausalTwin" else GRAY for m in order]
    for ax, st, title, pct in ((a1, risk, "True failure risk after the action", True),
                               (a2, cost, "Cost of the action", False)):
        ax.barh(y, st["mean"], color=colors, height=0.55)
        ax.errorbar(st["mean"], y, xerr=[st["mean"] - st["min"], st["max"] - st["mean"]], fmt="none",
                    ecolor=TEXT, elinewidth=1, capsize=3)
        ax.set_title(title, fontsize=9, color=TEXT, loc="left")
        if pct:
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        style(ax)
    a1.axvline(target, color=TEXT, linestyle="--", linewidth=1)
    a1.annotate(f"target {target:.0%}", (target, -0.9), color=TEXT, fontsize=7.5, ha="left", xytext=(3, 0),
                textcoords="offset points")
    a1.set_yticks(y, order, fontsize=8.5, color=TEXT)
    a1.set_ylim(-1.1, len(order) - 0.4)
    fig.suptitle(f"Clean scenario, target {target:.0%}: actions applied in the ground-truth simulator "
                 "(bar = mean, whisker = min–max over seeds)", fontsize=9.5, color=TEXT, x=0.01, ha="left")
    fig.subplots_adjust(left=0.2, right=0.98, top=0.85, bottom=0.08, wspace=0.08)
    FIG.mkdir(parents=True, exist_ok=True)
    p = FIG / f"validation_clean_target{int(target * 100)}.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_matrix(summ: pd.DataFrame, target: float):
    g = summ[summ.target == target]
    methods = [m for m in METHODS[:6] if m in set(g.method)]
    scen = [s for s in SCEN if s in set(g.scenario)]
    M = np.array([[g[(g.scenario == s) & (g.method == m)].met_target.iloc[0] /
                   g[(g.scenario == s) & (g.method == m)].n.iloc[0] for m in methods] for s in scen])
    fig, ax = plt.subplots(figsize=(8.2, 3.6), dpi=150)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#f3f8fe", "#84b9f3", "#1757ac"])
    ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(scen)):
        for j in range(len(methods)):
            n = g[(g.scenario == scen[i]) & (g.method == methods[j])]
            ax.text(j, i, f"{int(n.met_target.iloc[0])}/{int(n.n.iloc[0])}", ha="center", va="center", fontsize=8.5,
                    color="white" if M[i, j] > 0.6 else TEXT)
    ax.set_xticks(range(len(methods)), [m.replace(" (", "\n(") for m in methods], fontsize=7.5, color=TEXT)
    ax.set_yticks(range(len(scen)), scen, fontsize=8, color=TEXT)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"Seeds where the chosen action TRULY kept failure risk ≤ {target:.0%}", fontsize=9.5, color=TEXT,
                 loc="left")
    fig.tight_layout()
    p = FIG / f"met_target_matrix_target{int(target * 100)}.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def main():
    iv = pd.read_csv(RES / f"interventions_{NAME}_raw.csv")
    eff = pd.read_csv(RES / f"effects_{NAME}_raw.csv")
    meta = pd.read_csv(RES / f"cases_{NAME}_meta.csv")
    disc = pd.read_csv(RES / f"discovery_{NAME}_summary.csv")
    summ = intervention_summary(iv)
    summ.to_csv(RES / f"interventions_{NAME}_summary.csv", index=False)

    effs = []
    for scen, g in eff.groupby("scenario"):
        per_seed = []
        for _, h in g.groupby("seed"):
            nz = h[h.action != "no action"]
            big = nz.true_effect.abs() > 0.02
            per_seed.append({"p_mae": (h.est_p - h.true_p).abs().mean(),
                             "effect_mae": (nz.est_effect - nz.true_effect).abs().mean(),
                             "spearman": spearmanr(h.est_p, h.true_p).statistic,
                             "sign": (np.sign(nz.est_effect[big]) == np.sign(nz.true_effect[big])).mean(),
                             "coverage": h.covered.mean(),
                             "bias": (h.est_p - h.true_p).mean()})
        d = pd.DataFrame(per_seed).mean()
        effs.append({"scenario": scen, **d.to_dict()})
    effs = pd.DataFrame(effs).set_index("scenario").reindex([s for s in SCEN if s in set(eff.scenario)])
    effs.to_csv(RES / f"effects_{NAME}_summary.csv")

    global FIG
    FIG = RES / "figures" / NAME
    figs = [fig_clean(iv, t) for t in sorted(iv.target.unique(), reverse=True)]
    figs += [fig_matrix(summ, t) for t in sorted(iv.target.unique(), reverse=True)]

    L = [f"# CausalTwin evaluation report (`{NAME}` config)", "",
         "All data are **SIMULATED** (ground-truth cooling-system simulator). Generated by `scripts/make_report.py` "
         "from CSVs written by `scripts/run_discovery_eval.py` and `scripts/run_intervention_eval.py` with "
         f"`configs/{NAME}.toml` (held-out seeds; never used during development). Do not edit by hand.", ""]
    # headline: totals across scenarios and seeds
    iv2 = iv.copy()
    iv2["met"] = iv2.true_p <= iv2.target + 1e-12
    base = iv2[iv2.method == "No action"].set_index(["scenario", "seed", "target"]).true_hi.rename("base_hi")
    iv2 = iv2.join(base, on=["scenario", "seed", "target"])
    iv2["worse"] = iv2.true_p > iv2.base_hi
    head = []
    for m in METHODS:
        g = iv2[iv2.method == m]
        if g.empty or m == "No action":
            continue
        met = g[g.met]
        head.append({"method": m, "cases": len(g), "met target": f"{int(g.met.sum())} ({g.met.mean():.0%})",
                     "worse than no action": "–" if m == "Oracle single knob" else int(g.worse.sum()),
                     "median cost ratio when met": fmt((met.cost / met.oracle_single_cost).median(), False, 2),
                     "mean cost": fmt(g.cost.mean(), False)})
    n_seeds = iv.seed.nunique()
    commit = sys.argv[2] if len(sys.argv) > 2 else "see git history"
    L += ["## Headline (all scenarios, both targets)", "",
          f"{iv.scenario.nunique()} scenarios × {n_seeds} seeds ({', '.join(str(int(x)) for x in sorted(iv.seed.unique()))}) × "
          f"{iv.target.nunique()} targets. Code version: `{commit}`.", "", md_table(pd.DataFrame(head)), "",
          "`CausalTwin (no history check)` is an ablation of the history calibration. The oracle row is a cost "
          "yardstick found with the true simulator; no method can use it.", ""]
    L += ["## 1. Intervention validation (actions applied in the ground-truth simulator)", "",
          "Each method recommends an action for the same risk episode (92% load, 38 °C ambient, 2-hour horizon); "
          "the action is then executed in the true simulator (400 Monte Carlo runs). *Met target* = true failure "
          "probability ≤ target. *Worse than no action* = true risk above the no-action 95% interval. *Cost ratio* = "
          "cost ÷ cost of the cheapest single-knob action that truly meets the target (median over seeds where the "
          "method met the target; the oracle is a yardstick unavailable to any method).", ""]
    for target in sorted(iv.target.unique(), reverse=True):
        L += [f"### Target {target:.0%}", ""]
        rows = []
        for s in SCEN:
            for m in METHODS:
                r = summ[(summ.scenario == s) & (summ.target == target) & (summ.method == m)]
                if r.empty:
                    continue
                r = r.iloc[0]
                rows.append({"scenario": s, "method": m, "met target": f"{r.met_target}/{r.n}",
                             "worse than no action": r.worse_than_no_action if m not in ("No action", "Oracle single knob") else "–",
                             "true risk mean (max)": f"{fmt(r.true_p_mean)} ({fmt(r.true_p_max)})",
                             "cost mean": fmt(r.cost_mean, False), "cost ratio when met": fmt(r.cost_ratio_when_met, False, 2)})
        L += [md_table(pd.DataFrame(rows)), ""]
    viol = int(summ.constraint_violations.sum())
    L += [f"Constraint violations (actions outside operating limits) across all methods and cases: **{viol}**.", ""]
    L += ["## 2. Effect estimation accuracy (CausalTwin's fitted SCM vs real interventions)", "",
          "Fixed set of 9 actions + no action per case; mean over seeds. *Bias* = mean(estimated − true P). "
          "*Coverage* = share of true probabilities inside CausalTwin's 5–95% bootstrap band (parameter "
          "uncertainty only).", "",
          md_table(pd.DataFrame({"scenario": effs.index,
                                 "P(fail) MAE": [fmt(x) for x in effs.p_mae], "bias": [fmt(x) for x in effs.bias],
                                 "effect MAE": [fmt(x) for x in effs.effect_mae],
                                 "rank Spearman": [fmt(x, False, 2) for x in effs.spearman],
                                 "effect sign agreement": [fmt(x, True, 0) for x in effs.sign],
                                 "band coverage": [fmt(x, True, 0) for x in effs.coverage]})), ""]
    L += ["## 3. Causal discovery (graph recovery vs ground truth)", "",
          "PCMCI+ (ParCorr) vs pairwise Granger, 10,000 steps, mean ± sd over 5 seeds. Self-loops excluded; truth "
          "restricted to observed variables.", "", md_table(disc), ""]
    L += ["## 4. Baseline predictor quality", "",
          f"XGBoost hold-out AUC (final 20% of time), mean over cases: all sensors "
          f"{meta.xgb_holdout_auc_all.mean():.3f}, drivers only {meta.xgb_holdout_auc_drivers.mean():.3f}.", ""]
    L += ["## Figures", ""] + [f"![{p.stem}](figures/{NAME}/{p.name})" for p in figs] + [""]
    (RES / f"REPORT_{NAME}.md").write_text("\n".join(L))
    print("\n".join(L[:60]))


if __name__ == "__main__":
    main()
