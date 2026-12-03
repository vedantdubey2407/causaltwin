# Demo video script (about 4.5 minutes; limit 5)

The current version is the "CausalTwin demo shot list" page: it adds a 15-second introduction on the deck's cover slide and records "Seeing vs doing" before the seed-777 check, so the seed changes only once.

**Before recording**
- Open https://vedant2407-causaltwin.hf.space 5 minutes early so it wakes up; click through every page once.
- Browser at 100% zoom, full screen, notifications off. Record screen + voice (OBS, or Windows Game Bar: Win+Alt+R).
- Keep scenario **Clean, seed 0** loaded. Do one rehearsal of the seed 777 step so you know the wait (~35–60 s);
  cut that wait in editing, or say the line below while it computes.
- Numbers in *italics* are read off the screen: they come from the live app. Fixed numbers come from the frozen
  held-out evaluation and do not change.

| Time | Screen and clicks | Say |
|---|---|---|
| 0:00–0:20 | Overview, top of page | "Predictive maintenance can tell you a machine is likely to fail. It can't tell you what to change. CausalTwin learns cause and effect from sensor history, and recommends the cheapest action that actually prevents the failure. This is a simulated industrial cooling unit, facing a heavy shift on a hot afternoon." |
| 0:20–0:50 | Overview: risk scale, four numbers, "Why this action" | "With no action, the estimated risk of a trip is *82%*. CausalTwin searched *929* possible actions and recommends: raise coolant pump speed by *20*. Even its pessimistic estimate, *16%*, is under the 20% target. And it says why: pump speed drives coolant flow, which cools the machine. A history check confirms the model is not more optimistic than past failures." |
| 0:50–1:20 | Causal map (the pump is already selected: do not click it, a click turns the highlight off); then tick "Show the simulator's true graph" | "This map was learned from data alone: the engine never sees the simulator's equations. Selecting the pump shows its path to the trip limit. For evaluation only, I can overlay the true graph: most links are found; the ones it misses are shown honestly." |
| 1:20–2:00 | What-if: click "Lower the fan by 30", Run; then "Force the acoustic sensor to 40 dB", Run | "Now the trap. In history, a high fan speed goes with failures, because the fan controller speeds up when the machine is already hot. A correlation tool could say: lower the fan. The causal model says that raises risk, from *x* to *y*. And forcing the acoustic sensor down does almost nothing: it's a symptom of wear, not a cause. Predictive, but not a lever." |
| 2:00–2:40 | Top bar: seed 777, Simulate new history (cut the wait). What-if: pump speed, Shift by 15, tick "Also check in the real simulator", Run; scroll to the ground-truth box | "Is this cherry-picked? New random history, seed 777, never used before. Everything is recomputed: it again finds the pump. Now I apply the action in the real simulator, which the method never saw. The model said *73% to 10%*; reality: *48% to 6%*. The model was pessimistic about doing nothing, but the decision was right: the risk really falls under the target." |
| 2:40–3:20 | Seeing vs doing (switch back to seed 0 first, or show it on 777) | "Here every method recommends an action for the same situation, and each one is applied in the real simulator. Correlation-based tools pick bigger, more expensive changes, and sometimes ones that make things worse. Below, DoWhy checks one effect: the naive association versus the effect after adjusting for its causes, with three refutation tests." |
| 3:20–4:00 | Evaluation | "The full test: 7 scenarios, 10 unseen seeds, 2 targets, 140 cases, with the method frozen first. CausalTwin was never worse than doing nothing. The correlation baselines were worse in 17 to 108 cases and cost 3 to 6 times more. It isn't perfect: it meets the target in 75% of cases, and a hidden common cause defeats it. That's reported, not hidden." |
| 4:00–4:25 | Real data | "Finally, real data: 100 NASA jet engines run to failure. There's no true graph here, so I test stability. One hidden cause, wear, drives every sensor; once it's removed, no reliable sensor-to-sensor structure remains, so CausalTwin recommends nothing. It doesn't invent causes." |
| 4:25–4:40 | Overview, or the GitHub README | "Every number comes from scripts in the open repository, with 95 tests. CausalTwin: from a risk score to a decision you can trust. Thank you." |

**If you are short on time:** drop the Causal map ground-truth overlay (0:50–1:20) and shorten Seeing vs doing.
