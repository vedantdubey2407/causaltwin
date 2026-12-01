# CausalTwin: architecture notes

> Written at Stage 1 and updated after the build (1 Dec 2026). Sections 1–2 still hold. Sections 3–5 describe what
> was actually built. Section 6 is the original plan, kept for reference. Results are in the README.

## 1. The one rule that protects scientific validity

Two systems, hard-separated in code:

| | **A. Ground-truth simulator** (`causaltwin.simulator`) | **B. Causal inference engine** (`causaltwin.engine`) |
|---|---|---|
| Knows | True structural equations, true graph, regimes | Only an observational DataFrame + a `SystemSpec` (variable names, units, which are actionable, operating limits, intervention costs, trip thresholds). **No edges, no equations.** |
| Does | Generates data; executes *real* `do()` interventions by replacing equations and re-running the system | Discovers graph (PCMCI+), fits an estimated SCM on it, simulates *estimated* `do()`, recommends minimum-cost interventions |
| Imported by | `evaluation`, `api` | `evaluation`, `api` |

- `engine` and `baselines` must never import `simulator`. Enforced by `tests/test_isolation.py` (AST scan of every module).
- The only code that sees both sides is `evaluation/oracle.py` (scores the engine against ground truth) and the API layer (which wires them together for the demo). Ground truth is used to **score** discovery, never to **do** it.

## 2. Data contract between A and B

```
SystemSpec            # shared, contains NO causal structure
  variables: [name, unit, kind (sensor|actionable|outcome), bounds]
  actionable: {name: {min, max, step, cost_per_unit, setpoint}}
  trip_rules: temperature > 80 OR degradation > 0.5 OR vibration > 12.5 mm/s within a 120-minute horizon -> failure
  horizon_steps

ObservationalDataset  # what B receives
  df: time × variables (may contain NaN for missing samples)
  spec: SystemSpec
  meta: sampling interval, seed, scenario id (no ground truth)
```

## 3. Module map (as built)

```
backend/causaltwin/
  common/      spec.py (SystemSpec, Episode, ObservationalDataset), interventions.py (Intervention, Wilson CI), config.py
  simulator/   equations.py (15 structural equations), graph.py (true lagged graph), system.py (run, real do(),
               Monte Carlo failure probability), scenarios.py (7 scenarios incl. hidden confounder, regime shift)
  engine/      discovery.py (PCMCI+ ParCorr, Granger baseline, cache), graph_model.py (directed + unresolved links),
               scm.py (per-node OLS on discovered parents, linear/quadratic by hold-out, block bootstrap, estimated do()),
               optimizer.py (min-cost grid search, Q90-over-bootstraps rule, history calibration),
               observational.py (history check), dynamic.py (change detection, sliding windows, adaptation),
               refutation.py (back-door effect check with DoWhy refuters)
  baselines/   predictor.py (XGBoost + exact TreeSHAP), association_policy.py (what-if and SHAP-guided policies)
  evaluation/  graph_metrics.py, oracle.py (runs actions in the true simulator), experiments.py, intervention_eval.py
  realdata/    cmapss.py (NASA C-MAPSS loader, per-engine detrending, subsampled PCMCI+ stability)
  api/         main.py, state.py (sessions, jobs), schemas.py, common.py,
               routers/{simulator,causal,intervention,scenarios,evaluation}.py
backend/tests/ pytest suite (94 tests), including test_isolation.py
configs/       dev.toml (seeds 0–4), eval.toml (100–104), final.toml (200–209), change_detection.toml (300–309)
scripts/       run_discovery_eval, run_intervention_eval, make_report, run_change_detection_eval, run_cmapss_showcase
experiments/   results/ written only by the scripts
frontend/      Vite + React + TypeScript + Tailwind + Recharts + React Flow
```

## 4. End-to-end workflow

```mermaid
flowchart LR
  S[Ground-truth simulator] -->|observational df only| D[PCMCI+ discovery]
  D --> G[Lagged causal graph + confidence]
  G --> M[Estimated SCM fit]
  M --> W[What-if: estimated do&#40;a&#41;]
  W --> O[Min-cost optimizer]
  O --> R[Recommendation + CI + explanation]
  R -->|apply action| S2[Simulator REAL do&#40;a&#41;]
  H[History check] --> O
  B[XGBoost + SHAP baselines] -->|apply action| S2
  S2 --> E[Validation table: true failure rate after each action]
```

## 5. Key design choices (and the honest reasons)

Items 1–5 are the Stage 1 choices; notes in *italics* say what changed during the build.

1. **PCMCI+ with ParCorr.** Handles lagged and contemporaneous links, controls autocorrelation false positives. Assumes causal sufficiency (no hidden confounders), stationarity within a window, and linear-ish dependence. Contemporaneous directions can stay unresolved (Markov equivalence); we show them as undirected, not guessed. Measured runtime: ~1 s for 15 vars × 3000 steps, τ_max = 3, so bootstrap and sliding windows are affordable. *Built with 10,000-step histories; slow cumulative links are still missed (see README limitations).*
2. **Estimated vs. true interventions are different code paths.** The engine predicts `P(fail | do(a))` from its *fitted* SCM; the oracle measures it by actually re-running the simulator with the replaced equation. The difference between them is the reported intervention error.
3. **Misleading-correlation traps are physical, not artificial:** an observed confounder (load → temperature and vibration), a closed-loop controller (fan speed is raised *because* temperature is high, so it correlates positively with failure), and a downstream symptom sensor (acoustic emission caused by wear: highly predictive, causally inert). Whether the baseline actually falls for them is **measured, not forced**.
4. **Regime shift:** mid-stream coolant-pump fouling weakens coolant_flow → temperature, so the best intervention changes. The dynamic graph has to pick this up. *Built as link-coefficient change tests (z ≥ 25); adapting to post-change data did not help on dev, so it is optional, not default.*
5. **Optimizer:** exhaustive grid over a small actionable space (≤ 3 simultaneous actions, discretised). It claims optimality only *within that grid*.

## 6. Original day-by-day plan (Stage 1, for reference)

| Day | Stages | Exit criterion (tested) |
|---|---|---|
| **1 Dec** | 2 simulator + tests · 3 PCMCI+ discovery + P/R/F1/SHD · 4 fitted SCM + estimated do() · 6a XGBoost baseline | Discovery F1 reported on clean data; estimated vs true do() effect within CI on ≥1 scenario [T1] |
| **2 Dec** | 5 optimizer · 6b SHAP policy · 7 validation table and robustness sweep · dynamic graph · confidence layer | `scripts/run_evaluation.py` writes the baseline-vs-CausalTwin CSV end to end [T1 → T2] |
| **3 Dec** | 8 FastAPI · 9 dashboard · real-data showcase (C-MAPSS) | Dashboard runs on live API outputs only; feature freeze in the evening [T2 → T3] |
| **4 Dec** | 11 deploy (Render/HF + Vercel), README, disclosures | All links work in an incognito window |
| **5 Dec** | demo video, repo clean-up, **submit** | Form submitted |
| **6 Dec** | buffer only | — |

Fallback rule: if Tier 1 is not green by the end of 2 Dec, Day 3 goes to a minimal dashboard (overview, graph, what-if, recommender, evaluation) and the real-data showcase is dropped.
