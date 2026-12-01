# CausalTwin — Architecture & Implementation Plan (Stage 1)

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
  trip_rules: e.g. temperature > 95 °C OR wear > 0.8  -> failure
  horizon_steps

ObservationalDataset  # what B receives
  df: time × variables (may contain NaN for missing samples)
  spec: SystemSpec
  meta: sampling interval, seed, scenario id (no ground truth)
```

## 3. Module map

```
backend/causaltwin/
  common/      config.py (TOML dev/eval configs, env vars), logging.py, spec.py (SystemSpec, ObservationalDataset), seeds.py
  simulator/   equations.py (structural equations + physical justification), graph.py (true lagged graph),
               system.py (run, do(), Monte Carlo), scenarios.py (clean/noisy/confounded/shift/unseen-params)
  engine/      discovery.py (PCMCI+ ParCorr, Granger baseline, caching), graph_model.py (lagged graph + warnings),
               scm.py (fit per-node regressors on discovered parents), intervention.py (estimated do(), MC + CIs),
               optimizer.py (min-cost search under risk threshold), dynamic.py (sliding-window re-discovery),
               confidence.py (bootstrap edge stability, DoWhy refuters, explanations)
  baselines/   predictor.py (XGBoost failure predictor), association_policy.py (SHAP-guided action choice)
  evaluation/  graph_metrics.py (P/R/F1/SHD), oracle.py (runs actions in true simulator), experiments.py, report.py
  api/         main.py, schemas.py, routers/{simulator,causal,intervention,scenarios,evaluation}.py
backend/tests/ pytest suite (one file per requirement in the brief)
configs/       dev.toml (small, fast) and eval.toml (frozen, larger, used for every reported number)
experiments/   results/*.csv|json|png written only by scripts/run_evaluation.py
frontend/      Vite + React + Tailwind + Recharts + React Flow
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
  B[XGBoost + SHAP baseline] -->|apply action| S2
  S2 --> E[Validation table: true failure rate after each action]
```

## 5. Key design choices (and the honest reasons)

1. **PCMCI+ with ParCorr.** Handles lagged and contemporaneous links, controls autocorrelation false positives. Assumes causal sufficiency (no hidden confounders), stationarity within a window, and linear-ish dependence. Contemporaneous directions can stay unresolved (Markov equivalence); we show them as undirected, not guessed. Measured runtime: ~1 s for 15 vars × 3000 steps, τ_max = 3, so bootstrap and sliding windows are affordable.
2. **Estimated vs. true interventions are different code paths.** The engine predicts `P(fail | do(a))` from its *fitted* SCM; the oracle measures it by actually re-running the simulator with the replaced equation. The difference between them is the reported intervention error.
3. **Misleading-correlation traps are physical, not artificial:** an observed confounder (load → temperature and vibration), a closed-loop controller (fan speed is raised *because* temperature is high, so it correlates positively with failure), and a downstream symptom sensor (acoustic emission caused by wear: highly predictive, causally inert). Whether the baseline actually falls for them is **measured, not forced**.
4. **Regime shift:** mid-stream coolant-pump fouling weakens coolant_flow → temperature, so the best intervention changes. The dynamic graph has to pick this up.
5. **Optimizer:** exhaustive grid over a small actionable space (≤ 3 simultaneous actions, discretised). It claims optimality only *within that grid*.

## 6. Day-by-day plan (tiers in brackets)

| Day | Stages | Exit criterion (tested) |
|---|---|---|
| **1 Dec** | 2 simulator + tests · 3 PCMCI+ discovery + P/R/F1/SHD · 4 fitted SCM + estimated do() · 6a XGBoost baseline | Discovery F1 reported on clean data; estimated vs true do() effect within CI on ≥1 scenario [T1] |
| **2 Dec** | 5 optimizer · 6b SHAP policy · 7 validation table and robustness sweep · dynamic graph · confidence layer | `scripts/run_evaluation.py` writes the baseline-vs-CausalTwin CSV end to end [T1 → T2] |
| **3 Dec** | 8 FastAPI · 9 dashboard · real-data showcase (C-MAPSS) | Dashboard runs on live API outputs only; feature freeze in the evening [T2 → T3] |
| **4 Dec** | 11 deploy (Render/HF + Vercel), README, disclosures | All links work in an incognito window |
| **5 Dec** | demo video, repo clean-up, **submit** | Form submitted |
| **6 Dec** | buffer only | — |

Fallback rule: if Tier 1 is not green by the end of 2 Dec, Day 3 goes to a minimal dashboard (overview, graph, what-if, recommender, evaluation) and the real-data showcase is dropped.
