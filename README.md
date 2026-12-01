# CausalTwin: AI that discovers *why* a system is failing

**SpectoV National Hackathon SNH'26 · AI track · Problem SNH-AI-01 · individual submission**

**Live demo:** https://vedant2407-causaltwin.hf.space (Hugging Face Space; after idle time the first load can take
~30 s while it wakes up) · **API docs:** https://vedant2407-causaltwin.hf.space/docs

Most predictive maintenance models say *what* will happen ("82% chance this unit trips"). They cannot say whether
changing a sensor reading would actually prevent it, and acting on their correlations can make things worse.
CausalTwin learns a **causal model** of a (simulated) industrial cooling unit from sensor history alone, separates
correlation from the effect of an intervention, simulates what-if interventions, and recommends the **cheapest action
that keeps the failure risk under a target**. Every recommendation can be checked by actually applying it in a
ground-truth simulator.

> **All results in this repository come from SIMULATED data** (a cooling-unit simulator with a known causal structure).
> Nothing here is a claim about a real plant.

![Overview](docs/screenshots/overview.png)

---

## Contents
1. [Problem and users](#1-problem-and-users)
2. [What CausalTwin does](#2-what-causaltwin-does)
3. [Architecture](#3-architecture)
4. [Method](#4-method)
5. [Results (held-out evaluation)](#5-results-held-out-evaluation)
6. [Limitations](#6-limitations)
7. [Install and run](#7-install-and-run)
8. [API](#8-api)
9. [Reproducing every number](#9-reproducing-every-number)
10. [Disclosure: data, libraries, AI assistance](#10-disclosure-data-libraries-ai-assistance)
11. [Licence](#11-licence)

More: [judge Q&A](docs/JUDGE_QA.md) · [demo script](docs/DEMO_SCRIPT.md) · [architecture notes](docs/ARCHITECTURE.md)

---

## 1. Problem and users

**Users:** reliability and process engineers who must decide what to change *before* a risky operating period
(a heavy production shift on a hot afternoon) without stopping the plant.

**The trap:** in the simulated unit, a controller raises the cooling fan whenever the machine runs hot. In the history,
high fan speed is therefore one of the strongest warning signs of a trip (27% of high-fan periods were followed by a
trip versus 2% of low-fan periods). A correlation-driven tool concludes "lower the fan". Doing that in the simulator
raises the true failure risk from 48% to 70%. Seeing (P(failure | fan high)) is not doing (P(failure | do(lower fan))).

## 2. What CausalTwin does

| Capability (brief requirement) | Where |
|---|---|
| Ingest heterogeneous time-series | 15 sensors and set-points at 1-minute resolution, gaps allowed (`simulator/`, `engine/discovery.py`) |
| Discover causal relationships | PCMCI+ with lags; undirected links reported honestly (`engine/discovery.py`) |
| Separate correlation from intervention | Seeing table vs `do()` on the fitted model; DoWhy back-door check (`engine/observational.py`, `engine/refutation.py`) |
| Simulate what-if interventions | Equation replacement and forward simulation (`engine/scm.py`) |
| Predict downstream effects | Trajectories of temperature, vibration and degradation under `do()` |
| Recommend the smallest effective intervention | Minimum-cost search under a robust risk constraint (`engine/optimizer.py`) |
| Dynamic causal graph | Regime-change test on link strengths and sliding-window graphs (`engine/dynamic.py`) |
| Confidence and explanation layer | Bootstrap refits, history calibration, DoWhy refutations, causal-path explanations |

Dashboard pages: Overview (decision and risk), Sensors, **Causal map** (schematic, path highlighting, labelled
ground-truth overlay, change over time), What-if, Recommend, **Seeing vs doing** (every method's choice applied in the
simulator), Evaluation, Assumptions.

| Causal map with ground-truth overlay | Seeing vs doing |
|---|---|
| ![map](docs/screenshots/causal-map-truth.png) | ![seeing](docs/screenshots/seeing-vs-doing.png) |

## 3. Architecture

Two systems, separated in code and checked by a test (`tests/test_isolation.py`: the engine and the baselines never
import the simulator):

```mermaid
flowchart LR
  subgraph A["A. Ground-truth simulator (knows the true equations)"]
    S["Structural equations: 15 variables, lags, traps"] --> O["Observation layer: noise, gaps, hidden variables"]
    S --> R["REAL do(a), Monte Carlo"]
  end
  subgraph B["B. Causal engine (sees observational data only)"]
    D["PCMCI+ discovery"] --> M["Fitted SCM"]
    M --> W["Estimated do(a)"]
    W --> X["Min-cost optimizer"]
    H["History check"] --> X
    C["Change test"] --> M
  end
  O -->|"sensor table + operator spec (no edges, no equations)"| D
  X -->|"recommended action"| R
  BL["XGBoost + SHAP baselines"] -->|"their actions"| R
  R --> E["Evaluation: true risk after each method's action"]
```

```
backend/causaltwin/
  common/      spec (what the engine may know), interventions, config
  simulator/   ground truth: equations, graph, system (real do()), scenarios
  engine/      discovery, graph model, SCM + estimated do(), optimizer, dynamic graph, refutation, observational
  baselines/   XGBoost predictor, association-based policies (what-if, SHAP-guided)
  evaluation/  graph metrics, oracle (the only module touching both sides), experiment runners
  api/         FastAPI app, routers, schemas, session store
frontend/      Vite + React + TypeScript + Tailwind + Recharts + React Flow
scripts/       evaluation runners and report generator
configs/       dev.toml (development), eval.toml (v1), final.toml, change_detection.toml
experiments/results/   CSVs, REPORT_*.md, figures (all script-generated)
```

## 4. Method

### 4.1 The simulated unit (ground truth)
15 variables, 1-minute steps, each with a structural equation and a one-line physical justification
(`simulator/equations.py`): ambient temperature, humidity, production load, motor current, pump speed, lubrication
rate, fan speed, coolant flow, coolant pressure, coolant outlet temperature, machine temperature, vibration, bearing
degradation, acoustic emission, oil temperature. Mild nonlinearities (convex heating, clipping, a hinge in damage),
process and measurement noise. Deliberate traps:
- **Confounder:** load drives both heat and vibration.
- **Feedback controller:** fan speed rises with temperature (the fan trap).
- **Symptom sensors:** acoustic emission and oil temperature predict failure but cause nothing.
- **Regime shift:** coolant-line fouling halves how much flow the pump delivers.

**Failure** is a protective trip: temperature > 80 °C, degradation > 0.5 or vibration > 12.5 mm/s at any minute of a
2-hour episode. The **risk episode**: the unit runs normally, then 92% load on a 38 °C afternoon begins and the
action is applied at that moment. True risk is the share of 400 Monte Carlo runs of the real simulator that trip.

### 4.2 Causal discovery: PCMCI+
Why: it handles lagged and same-minute links, and its momentary-conditional-independence step controls the false
positives that autocorrelation causes in naive tests. It uses the **ParCorr** (partial correlation) test because
nonlinear tests are far slower and the simulator's nonlinearity is mild.
Assumptions: no unobserved common causes, stable behaviour within the analysed window, faithfulness, approximately
linear dependence. Lagged links are oriented by time; same-minute links are oriented only where the data allow and
are otherwise **reported as undirected**, never guessed. Baseline: pairwise Granger causality (predictiveness, not
causation).

### 4.3 Structural model and interventions
Each variable is regressed on its discovered parents (linear, or with squared terms when that clearly wins on a
chronological hold-out). Disturbances are resampled jointly from the fitted residuals. **do(X = x)** replaces X's
equation by a constant, cutting any feedback into X; a *shift* adds a constant to X's natural value. The modified
model is run forward through the episode; P(failure | do(a)) is the share of simulated futures that trip.
Exogenous drivers named in a forecast (load, ambient) follow a level-shift model around the forecast level.

### 4.4 Minimum-cost recommendation

minimise Cost(a) = Σ cost_per_unit × |change|, subject to Q90[ P(failure | do(a)) ] ≤ target and a within operating limits.

Exhaustive search over about 930 single and two-knob set-point shifts. Pass 1 screens every candidate with the fitted
model; dominated combinations are dropped; pass 2 re-checks the cheapest promising ones on 10 block-bootstrap refits
and applies the 90th-percentile rule. The answer is the cheapest option **within this grid**, not a proven global
optimum. Output: action, risk before and after, cost, alternatives, causal paths, risk by trip rule, assumptions.

### 4.5 Confidence layer
- **History check.** Load and ambient are exogenous, and "no action" continues the normal operating policy, so the
  failure rate after historically similar conditions estimates the no-action risk without any causal model. If the
  model is more optimistic, its trip-severity distribution is mapped onto history (a + b·severity, b ≥ 1; one-sided:
  never more optimistic). Effects of actions still come from the causal model.
- **Bootstrap refits** (parameter uncertainty for the discovered graph).
- **Dynamic graph.** Every link's coefficient is refitted before and after each candidate split; a regime change is
  declared if a link changes by ≥ 30% with z ≥ 25 (thresholds set on development seeds). Recommendations carry a
  warning when a change is detected; re-learning from post-change data is optional.
- **DoWhy effect check.** Back-door adjusted effect of a knob on a trip variable (adjusting for the knob's
  discovered causes), shown next to the naive association, with placebo, random-common-cause and data-subset
  refutations. Example (dev data): fan → temperature, naive +0.40 °C per %, adjusted +0.017.

### 4.6 Baselines (same actions, costs, target and robust rule)
- **A: XGBoost failure predictor** (trip within 2 hours), tuned by time-ordered cross-validation; exact TreeSHAP.
- **B1 what-if:** shift a knob's feature in historically similar states and hold everything else as observed.
- **B2 SHAP-guided:** move the actionable knob with the largest mean |SHAP|, in SHAP's direction.
Each comes in two variants: all sensors, and drivers only (knobs and exogenous inputs, so mediators are not frozen).
SHAP explains predictions; it is not presented as a causal method.

## 5. Results (held-out evaluation)

All numbers come from `scripts/` and are in `experiments/results/`. Development and tuning used seeds 0–4 only. The
method was frozen at commit `c6c42dc` and run **once** on fresh seeds 200–209 (7 scenarios × 10 seeds × targets of 20%
and 10%). Every method's action was **applied in the ground-truth simulator**. Full tables:
[`REPORT_final.md`](experiments/results/REPORT_final.md).

### 5.1 Interventions (140 cases per method)

| Method | Truly met target | Worse than doing nothing | Median cost vs cheapest effective single change |
|---|---|---|---|
| **CausalTwin** | **105 (75%)** | **0** | **1.6×** |
| CausalTwin without history check (ablation) | 83 (59%) | 0 | 1.3× |
| B1 what-if, all sensors | 114 (81%) | 17 | 6.5× |
| B2 SHAP, all sensors | 106 (76%) | 32 | 4.3× |
| B1 what-if, drivers only | 109 (78%) | 24 | 3.3× |
| B2 SHAP, drivers only | 9 (6%) | 108 | – |

Reading it honestly:
- CausalTwin is the **only method never worse than doing nothing**, and its actions cost **2–4× less** than the
  baselines'. On clean data it meets the 20% target in 10/10 cases at 1.75× the cheapest possible cost; B1 needs 13.8×.
- Its success rate is **slightly lower** than the brute-force baselines (75% vs 76–81%), which mostly succeed by
  cutting production heavily, and sometimes backfire.
- The history check raises success from 59% to 75% on unseen seeds.
- By scenario (20% target, of 10): clean 10, unseen parameters 10, strong nonlinearity 9, high noise 8, missing data 7,
  **regime shift 5**, **hidden confounder 1** (no method exceeds 1/10 there).

![validation](experiments/results/figures/final/validation_clean_target20.png)

### 5.2 Causal discovery (directed links vs the true graph, mean over 10 seeds)

| Scenario | PCMCI+ precision / recall / F1 | PCMCI+ SHD | Granger F1 | Granger SHD |
|---|---|---|---|---|
| Clean | 0.90 / 0.85 / **0.87** | 5.2 | 0.36 | 48.5 |
| Unseen parameters | 0.86 / 0.84 / 0.85 | 5.9 | 0.35 | 48.8 |
| Missing data (10%) | 0.91 / 0.80 / 0.85 | 5.6 | 0.36 | 46.6 |
| Strong nonlinearity | 0.84 / 0.86 / 0.85 | 6.6 | 0.35 | 50.0 |
| Hidden confounder | 0.87 / 0.85 / 0.86 | 4.6 | 0.40 | 35.2 |
| Regime shift (pooled) | 0.78 / 0.75 / 0.76 | 9.4 | 0.33 | 51.5 |
| High noise | 0.54 / 0.73 / 0.62 | 17.8 | 0.33 | 54.6 |

Granger finds about 97% of true links, but most of what it proposes is wrong (precision about 0.2): predictive is not
causal.

### 5.3 Effect estimation (fitted model vs real interventions, 10 actions per case)
Ranking of actions by estimated vs true risk: Spearman 0.94–0.96 (clean, regime shift), 0.72–0.92 elsewhere. Effect
direction correct in 66–100% of non-trivial actions. Absolute risk levels are biased (clean +11 points, regime shift
−34 points). Bootstrap bands cover the true risk in only 6–19% of cases: they capture parameter uncertainty, not
links the discovery missed. This is why the history check exists.

### 5.4 Regime-change detection (fresh seeds 300–309)
Regime shift detected in **10/10** cases (mean location error 350 minutes out of 10,000; the changed link reported is
pump → coolant flow in 8/10). False alarms: **1/60** in scenarios without a shift. Re-learning from post-change data
did *not* improve recommendations on development seeds (3/5 vs 4/5): the risk episode lies outside what the fouled
plant has experienced, so it remains an option, not the default.

### 5.5 Real-data showcase: NASA C-MAPSS FD001 (no ground truth)
The discovery engine was run on an independent data set: 100 simulated turbofan engines run to failure
(20,631 flight cycles; 15 informative channels, 6 constant ones dropped). There is **no known causal graph**,
so this checks stability, not correctness. Script: `scripts/run_cmapss_showcase.py` → `experiments/results/cmapss_fd001.json`.

- **The hidden common cause dominates.** Each engine's wear moves all sensors together: mean |correlation| between
  sensors is 0.52 raw and 0.06 after removing a quadratic trend per engine. Discovery runs on the detrended data.
- **Seeing, not doing.** Raw sensors predict remaining life well (|r| up to 0.70 for Ps30), entirely through that
  shared wear. They are warning signs, not levers.
- **Stability.** PCMCI+ was run on 20 random groups of 30 engines (lag ≤ 1 cycle, α = 0.001, conditioning sets ≤ 2).
  Nine links appeared in at least 60% of runs. Engines 1–50 and 51–100, analysed separately, agreed on only
  3 of 20 stable links (Jaccard 0.15).
- **Only the definitional pair is reproducible.** The three links stable in both halves all join physical and corrected
  core speed (Nc, NRc), which are related by definition: a sanity check, not a discovery. The fan-speed pair
  (Nf, NRf) is also definitional and stable overall, though not in both halves. The other links are weak
  (partial |r| 0.05–0.07) and not reproducible across halves.
- **Conclusion:** beyond the wear trend and definitional ties, this data shows no reliable sensor-to-sensor structure
  at this resolution. FD001 has no operator set-points, so no intervention is recommended on it.

## 6. Limitations
- **Synthetic validation only.** The simulator is ours; the traps are realistic but designed.
- **Slow, cumulative effects are missed** at 1-minute resolution (temperature → degradation, and ambient → temperature
  on some seeds): PCMCI's MCI step conditions away a slowly drifting cause. The history check partly compensates.
- **Hidden confounders** break discovery and estimation; no method succeeds in that scenario.
- **Linear CI test and fitted model:** strong nonlinearity or saturation reduces accuracy.
- **Absolute risk is fragile** (failure is a tail event); rankings and directions are more reliable than levels.
- **The optimizer** searches a grid of at most two simultaneous set-point changes; it is not a proven optimum.
- **Refutation tests** check the robustness of an estimate, not the correctness of the graph; rows are
  autocorrelated, so p-values are indicative.
- **Real-data showcase** (C-MAPSS) has no ground truth and found no reproducible structure beyond the wear trend;
  it shows the method behaves sensibly on real-format data, not that it works on industrial systems.

## 7. Install and run

Requirements: Python 3.11+, Node 18+.

```bash
git clone https://github.com/vedantdubey2407/causaltwin && cd causaltwin
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                                                              # 90 tests, about 5 minutes

uvicorn causaltwin.api.main:app --app-dir backend --port 8000       # API; docs at http://localhost:8000/docs
cd frontend && npm install && npm run dev                           # dashboard at http://localhost:5173
```
Environment variables: see `.env.example` (backend) and `frontend/.env.example` (`VITE_API_URL` for production).

### Docker (API and dashboard on one port)
```bash
docker build -t causaltwin .          # ~10 min: installs, builds the dashboard, precomputes the default demo
docker run -p 7860:7860 causaltwin    # open http://localhost:7860
```
The image needs about 2 GB of RAM (one recommendation computed from scratch peaks at ~1.5 GB). The build
precomputes each scenario's default view (seed 0) with `scripts/prewarm_demo.py`. Results are deterministic, so
this only saves time, and a test checks that a cached recommendation equals a recomputed one.
The live demo runs as a free Hugging Face Space (Gradio SDK, ZeroGPU hardware; the app uses no GPU) from
`deploy/huggingface-gradio/app.py`. It clones the `deploy` branch (main + the built dashboard), made by
`scripts/make_deploy_branch.sh`; after a change, run that script and restart the Space. `deploy/huggingface/` is the
Docker-SDK alternative (needs a paid Space).

## 8. API

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Liveness |
| `POST /api/simulator/generate` | Simulate plant history for a scenario |
| `GET /api/simulator/status`, `GET /api/simulator/series` | Datasets and spec; sensor series |
| `POST /api/causal/discover` | PCMCI+ (or Granger); fits the structural model; `adaptive` option |
| `GET /api/causal/graph` | Discovered graph; `include_truth=true` adds the labelled ground truth and metrics |
| `GET /api/causal/dynamic` | Regime-change test, sliding-window graphs, link stability |
| `POST /api/causal/effect-check` | DoWhy adjusted vs naive effect with refutations |
| `GET /api/causal/observational` | "Seeing": failure rate after high vs low readings |
| `POST /api/intervention/simulate` | Estimated P(failure \| do(actions)), uncertainty, trajectories, optional real check |
| `POST /api/intervention/recommend` | Cheapest action meeting a risk target |
| `POST /api/scenarios/compare` → `GET /api/jobs/{id}` | All methods' actions applied in the simulator |
| `POST /api/evaluation/run`, `GET /api/evaluation/results` | Quick single case; reported results |
| `GET /api/evaluation/realdata` | Precomputed C-MAPSS showcase (404 until the script has been run) |

Ground-truth content is never returned unless requested, and it is always labelled.

## 9. Reproducing every number

```bash
python scripts/run_discovery_eval.py configs/final.toml           # graph recovery
python scripts/run_intervention_eval.py configs/final.toml        # validation table (about 2 h on 2 CPUs; resumable)
python scripts/make_report.py final c6c42dc                       # REPORT_final.md and figures
python scripts/run_change_detection_eval.py                       # regime-change detection
python scripts/run_cmapss_showcase.py /path/to/CMAPSSData 20      # real-data showcase (~13 min, needs NASA files)
```
`configs/eval.toml` reproduces the earlier v1 run (seeds 100–104), kept in the repository as a record.

## 10. Disclosure: data, libraries, AI assistance

**Data:** all results in sections 5.1–5.4 use data generated by this project's simulator. Section 5.5 uses
NASA C-MAPSS (FD001 training set): A. Saxena and K. Goebel (2008), "Turbofan Engine Degradation Simulation Data Set",
NASA Ames Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA. The data files are not
included in this repository; download them from the NASA Open Data Portal and pass the folder to the script.

**Libraries:** Tigramite (PCMCI+, GPL-3.0), DoWhy (MIT), XGBoost (Apache-2.0), NumPy, pandas, SciPy, scikit-learn,
NetworkX, FastAPI, Pydantic, Uvicorn, python-dotenv, matplotlib; React, Vite, TypeScript, Tailwind CSS, Recharts,
React Flow (@xyflow/react), Barlow typeface (SIL Open Font License). No pretrained models and no external APIs at
runtime.

**AI assistance:** development was assisted by Claude (Anthropic) as an AI coding assistant, used for implementation,
debugging, test writing and drafting documentation. Problem framing, design decisions (for example trip-based
failure, keeping the realistic simulator physics rather than tuning it to the method, the history check, freezing the
method before the final run) and every reported result were reviewed and are verifiable through the included tests
and scripts.
<!-- Edit this paragraph so it accurately describes your own process before submitting. -->

## 11. Licence
Copyright © 2026 Vedant Dubey. Released under the **GNU General Public License v3.0** (see [LICENSE](LICENSE)),
because CausalTwin builds on Tigramite, which is GPL-3.0. You may use, study, change and share this code; versions you
distribute must stay under GPL-3.0 and include their source. NASA C-MAPSS data are not included and remain under
NASA's terms.
