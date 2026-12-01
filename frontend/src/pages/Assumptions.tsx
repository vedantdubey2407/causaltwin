import { Page, Panel } from "../components/ui";

const ITEMS: { q: string; a: string }[] = [
  { q: "Seeing is not doing", a: "P(failure | fan is high) is high because the controller raises the fan when the machine is hot. P(failure | do(lower the fan)) is higher still, because lowering it removes cooling. The engine estimates the second kind of quantity by replacing the changed variable's equation in its model and running the model forward." },
  { q: "How causes are found", a: "PCMCI+ tests, for every pair of variables and time lag, whether they are still dependent after conditioning on other likely causes. Dependence that disappears is explained away (a common cause or an intermediate step); what remains becomes a causal link. Links within the same minute whose direction the data cannot decide are left undirected." },
  { q: "What the discovery assumes", a: "No unmeasured common causes, stable behaviour within the analysed window, and roughly linear relationships (the ParCorr test). When these fail, links can be missed or invented. Slow, cumulative effects (for example temperature slowly wearing the bearing) are often missed at one-minute resolution." },
  { q: "Adjusting for confounders", a: "Production load drives both heat and vibration. Because load is measured and appears in the learned model, its influence is held fixed when estimating what a set-point change does (the same idea as back-door adjustment). If load were not measured, no method working from this data could separate its effect; the evaluation's hidden-confounder scenario shows this." },
  { q: "Uncertainty shown", a: "Ranges come from refitting the model on resampled history (parameter uncertainty) and from repeated simulated futures. They do not cover links the discovery missed. The history cross-check partly guards against that: if failures followed similar conditions more often than the model predicts, the model's risk scale is calibrated upward, never downward." },
  { q: "What the recommendation is", a: "The cheapest action in a grid of single and paired set-point changes whose 90th-percentile estimated risk is within the target. It is not proven to be the global optimum." },
  { q: "Where the data comes from", a: "A simulated cooling unit with a known causal structure, so every recommendation can be checked by actually applying it. No result here is a claim about a real plant." },
];

export function Assumptions() {
  return (
    <Page title="Assumptions and limits" intro="What the method relies on, and where it is known to fail.">
      <div className="grid gap-3 max-w-[860px]">
        {ITEMS.map((x) => (
          <Panel key={x.q} title={x.q}><p className="text-[14.5px] max-w-[78ch]">{x.a}</p></Panel>
        ))}
      </div>
    </Page>
  );
}
