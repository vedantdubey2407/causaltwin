# Demo video script (about 3 minutes)

Record from a local run (no cold starts). Start the API and dashboard, open http://localhost:5173, let the clean
scenario (seed 0) load fully before recording. Pre-run "Seeing vs doing" once so its comparison is ready, or cut the
wait in editing.

| Time | Screen | Say |
|---|---|---|
| 0:00–0:20 | Overview | "Predictive maintenance tells you a machine will fail. It doesn't tell you what to change. CausalTwin does. This is a simulated cooling unit facing a heavy shift on a hot afternoon." |
| 0:20–0:45 | Overview hero | "Without action, the model estimates a high risk of a trip. Its answer: raise coolant pump speed by 20. That's the cheapest of about 900 options that keeps risk under 20%, and here's why: pump speed drives coolant flow, which cools the machine." |
| 0:45–1:15 | Causal map | "This map was learned from sensor history alone. Selecting the pump lights its path to the trip limit. Turning on the ground truth shows what it got right and what it missed, like this slow link into bearing degradation." |
| 1:15–1:50 | Seeing vs doing | "Here's the trap. In history, high fan speed comes right before failures, because a controller raises the fan when the machine is hot. A SHAP-based tool says: lower the fan. We applied every method's choice in the real simulator. Lowering the fan raised the true risk to 70%, worse than doing nothing. CausalTwin's choice: 3%." |
| 1:50–2:10 | Seeing vs doing, effect check | "The same thing in numbers: the naive association says the fan heats the machine. Holding its causes fixed, the effect almost vanishes. That's back-door adjustment, with three refutation tests." |
| 2:10–2:30 | What-if | "Any change can be tested: lowering the fan by 30 raises estimated risk; the real simulator agrees." |
| 2:30–2:50 | Causal map, regime shift scenario | "If the plant changes, for example a fouled coolant line, the engine detects it from data and names the link that weakened." |
| 2:50–3:10 | Evaluation | "On 140 held-out cases, CausalTwin was never worse than doing nothing and cost two to four times less than the baselines. It isn't perfect: it meets the target slightly less often than brute-force production cuts, and it struggles when a key cause isn't measured. Everything is reproducible from the repository." |
