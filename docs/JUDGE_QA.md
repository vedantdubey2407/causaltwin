# Likely judge questions, with short answers

**What is the difference between conditioning and do()?**
P(failure | fan = high) is computed from the history: it averages over everything that tends to happen when the fan is
high, including the fact that the controller raises it *because* the machine is hot. P(failure | do(fan = high))
asks what happens if we *set* the fan high regardless of why: in the model we replace the fan's equation with a
constant, which cuts the arrow from temperature into the fan, and run the system forward. The two differ whenever
there is a common cause or feedback. In our data: seeing says high fan → 27% failures vs 2%; doing says lowering the
fan raises risk (48% → 70% true).

**What is conditional independence and why does PCMCI use it?**
X and Y are conditionally independent given Z if, once Z is known, X tells you nothing more about Y. If two variables
are correlated only through a common cause or an intermediate step, the dependence disappears when we condition on
it. PCMCI tests, for every pair and lag, whether X(t−τ) and Y(t) remain dependent after conditioning on the other
likely causes (including their own past). Remaining dependence becomes a causal link. The momentary condition on
both variables' pasts is what keeps autocorrelation from creating false links.

**What is back-door adjustment?**
A back-door path is a non-causal path from treatment to outcome that starts with an arrow *into* the treatment (e.g.
fan ← temperature → future temperature). Adjusting for a set of variables that blocks all such paths (and contains
no descendants of the treatment) turns the conditional association into the causal effect. The treatment's own
parents always form such a set if the graph is right and nothing is hidden. Our DoWhy check does exactly that: fan →
temperature naive slope +0.40 °C per %, adjusted for the fan's discovered causes +0.017.

**How do you know the graph is right?**
In the simulator we know the true graph, so we measure it: PCMCI+ directed-link F1 0.85–0.87 on held-out seeds in
most scenarios (Granger 0.33–0.40), and we show the comparison in the dashboard. On real data we could not; there we
would report stability across time windows and bootstrap samples instead, and say so.

**Isn't the simulator designed to make your method win?**
We tried not to let it: development used seeds 0–4 only; the method was frozen, then run once on fresh seeds; the
baselines were tuned by cross-validation and given two feature sets; when the simulator's damage function made
discovery fail we kept that case as a separate "strong nonlinearity" scenario instead of deleting it. And the
results include where we lose: success rate 75% vs 76–81% for the brute-force baselines, 5/10 under regime shift,
1/10 with a hidden confounder.

**Why does a baseline succeed more often than CausalTwin?**
It mostly cuts production hard (mean cost 92–111 vs 43), which nearly always lowers risk but is expensive, and its
correlation-based choices sometimes backfire (17–32 cases worse than doing nothing). CausalTwin finds cheaper levers
(pump speed) because it can trace pump → coolant flow → temperature, but it sometimes underestimates risk when the
discovery misses a slow link.

**What does the history check do, and isn't it cheating?**
It uses only observational data. Load and ambient temperature are external drivers, and "no action" continues the
normal operating policy, so the failure rate that followed similar historical conditions is an estimate of the
no-action risk. If the causal model is more optimistic than that, we calibrate its risk scale upward (never
downward). It was developed on dev seeds and confirmed on unseen seeds (59% → 75% success).

**What happens with a hidden confounder?**
If load is not measured, its effect on both heat and vibration cannot be separated from the knobs' effects. Discovery
still finds a plausible graph, but estimates are biased, and the forecast heavy-load period is invisible to the
model. No method in our evaluation succeeds there (≤ 1/10). This is a fundamental limit of observational data, which
we report rather than hide.

**Why PCMCI+ and not LPCMCI or a neural method?**
PCMCI+ is fast (about 5 s for 15 variables × 10,000 minutes), handles lags and same-minute links, and is well
understood. LPCMCI handles hidden confounders but is much slower and less stable; neural methods give weaker
guarantees and are harder to validate. We state the causal-sufficiency assumption explicitly.

**Is the recommendation optimal?**
It is the cheapest option in an exhaustive grid of ~930 single and paired set-point changes that passes a robust
rule (90th-percentile estimated risk within target). We do not claim global optimality.

**How do you handle the regime shift?**
A change test compares each link's strength before and after every candidate split. On fresh seeds it found 10/10
shifts with 1/60 false alarms, and it names the changed link (pump → coolant flow). Recommendations then carry a
warning. Re-learning from post-change data is optional because it did not help on dev seeds: the risk episode lies
outside what the changed plant has experienced.

**What is AI-assisted in this project?**
See the disclosure in the README. Be ready to explain every module yourself.
