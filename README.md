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
