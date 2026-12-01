# CausalTwin — AI that discovers *why* a system is failing

SpectoV National Hackathon SNH'26 · AI track · Problem SNH-AI-01.

Most predictive models say *what* will fail. CausalTwin learns a causal model of a (simulated) industrial cooling system from observational sensor data, separates correlation from interventional effect, simulates what-if interventions, and recommends the **cheapest intervention that keeps failure risk below a target**, then checks that recommendation by actually applying it in a ground-truth simulator.

> Status: Stage 1 (architecture). See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Results, install, API docs and disclosures are added as each stage lands. Every number in this README will come from `scripts/run_evaluation.py`.

## Quick start (dev)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
```

## Run the API
```bash
uvicorn causaltwin.api.main:app --app-dir backend --port 8000
# interactive docs: http://localhost:8000/docs
```

| Endpoint | What it does |
|---|---|
| `GET /api/health` | Liveness |
| `POST /api/simulator/generate` | Simulate plant history for a scenario (SIMULATED data) |
| `GET /api/simulator/status` | Datasets in memory, system spec, scenarios |
| `GET /api/simulator/series` | Down-sampled sensor series for monitoring |
| `POST /api/causal/discover` | PCMCI+ (or Granger) on observational data; fits the structural model |
| `GET /api/causal/graph` | Discovered graph; `include_truth=true` adds the labelled ground truth + recovery metrics |
| `GET /api/causal/observational` | "Seeing": failure rate when each variable was high vs low |
| `POST /api/intervention/simulate` | What-if: estimated P(failure \| do(actions)), uncertainty, trajectories, optional ground-truth check |
| `POST /api/intervention/recommend` | Cheapest action meeting a risk target, with explanation and alternatives |
| `POST /api/scenarios/compare` | Job: CausalTwin vs baselines, each action applied in the ground-truth simulator |
| `GET /api/jobs/{id}` | Job status / result |
| `POST /api/evaluation/run` | Job: quick single-case evaluation (exploration only) |
| `GET /api/evaluation/results` | Reported evaluation summaries (`config=final` or `eval`) |

## Run the dashboard
```bash
# terminal 1: API (see above) on :8000
cd frontend && npm install && npm run dev     # http://localhost:5173 (proxies /api to :8000)
npm run build                                  # production build in frontend/dist; set VITE_API_URL to the API's URL
```
The dashboard only displays values returned by the API. Ground-truth content (true graph, real-simulator checks) is
opt-in and always tagged "Ground truth (simulator)".
