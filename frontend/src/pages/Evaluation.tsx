import { useEffect, useState } from "react";
import { api } from "../api";
import { ErrorNote, Note, Page, Panel, Working } from "../components/ui";
import { num, pct, SCENARIO_NAMES } from "../state";

const METHODS = ["CausalTwin", "CausalTwin (no history check)", "B1 what-if (all sensors)", "B2 SHAP (all sensors)",
  "B1 what-if (drivers)", "B2 SHAP (drivers)"];
const SCEN = ["clean", "unseen_params", "missing_data", "high_noise", "strong_nonlinearity", "regime_shift", "hidden_confounder"];
const parse = (s: string) => { const m = String(s).match(/[-\d.]+/g); return m ? m.map(Number) : [NaN, NaN]; };

export function Evaluation() {
  const [config, setConfig] = useState<"final" | "eval">("final");
  const [d, setD] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [target, setTarget] = useState(0.2);
  useEffect(() => { setD(null); api.results(config).then(setD).catch((e) => setErr(e.message)); }, [config]);

  const cell = (s: string, m: string) => d?.by_scenario.find((r: any) => r.scenario === s && r.method === m && Math.abs(r.target - target) < 1e-9);
  return (
    <Page title="Evaluation on held-out cases"
      intro="Every method's action was applied in the ground-truth simulator. These numbers come from the evaluation scripts; nothing on this page is recomputed in the browser."
      actions={
        <div className="flex border border-rule text-[13.5px]">
          {(["final", "eval"] as const).map((c) => (
            <button key={c} onClick={() => setConfig(c)} className={`px-3 h-9 ${config === c ? "bg-ink text-white" : "bg-surface"}`}>
              {c === "final" ? "Final (seeds 200–209)" : "v1 (seeds 100–104)"}
            </button>
          ))}
        </div>}>
      {err && <ErrorNote>{err}</ErrorNote>}
      {!d && !err && <Working text="Loading results…" />}
      {d && (
        <div className="grid gap-4">
          <Panel title="All scenarios and both targets" note={`${d.scenarios.length} scenarios × ${d.seeds.length} seeds × 2 targets, simulated data`}>
            <table className="w-full text-[14px]">
              <thead><tr className="text-left text-ink-2 border-b border-rule">
                <th className="py-1.5 font-medium">Method</th><th className="font-medium text-right">Truly met target</th>
                <th className="font-medium text-right">Worse than doing nothing</th><th className="font-medium text-right">Cost vs best possible (median)</th>
                <th className="font-medium text-right">Mean cost</th>
              </tr></thead>
              <tbody>
                {d.headline.map((h: any) => (
                  <tr key={h.method} className={`border-b border-rule-soft ${h.method === "CausalTwin" ? "bg-causal-soft/60 font-medium" : ""}`}>
                    <td className="py-1.5">{h.method}</td>
                    <td className="text-right tnum">{h.met_target} of {h.cases} ({pct(h.met_rate)})</td>
                    <td className={`text-right tnum ${h.worse_than_no_action > 0 ? "text-trip" : ""}`}>{h.worse_than_no_action ?? "–"}</td>
                    <td className="text-right tnum">{h.median_cost_ratio_when_met == null || h.method === "B2 SHAP (drivers)" ? "–" : `${num(h.median_cost_ratio_when_met, 1)}×`}</td>
                    <td className="text-right tnum">{num(h.mean_cost, 0)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="text-[13px] text-ink-2 mt-2 max-w-[90ch]">The oracle is the cheapest single change that truly meets the target, found with the simulator. It is a yardstick no method can use.
              Baselines reach the target slightly more often mainly through large production cuts, at several times the cost, and some of their choices made the unit less safe than doing nothing.</p>
          </Panel>

          <Panel title="Seeds where the chosen action truly met the target" note={
            <span className="flex gap-2">{[0.2, 0.1].map((t) => <button key={t} onClick={() => setTarget(t)} className={`px-2 border ${target === t ? "border-ink" : "border-rule"}`}>target {pct(t)}</button>)}</span>}>
            <div className="overflow-x-auto">
              <table className="text-[13.5px] w-full">
                <thead><tr className="text-left text-ink-2">
                  <th className="py-1.5 font-medium pr-3">Scenario</th>
                  {METHODS.map((m) => <th key={m} className="font-medium px-1 text-center text-[12.5px] leading-tight w-[110px]">{m}</th>)}
                </tr></thead>
                <tbody>
                  {SCEN.map((s) => (
                    <tr key={s}>
                      <td className="py-1 pr-3 whitespace-nowrap">{SCENARIO_NAMES[s]}</td>
                      {METHODS.map((m) => {
                        const c = cell(s, m);
                        if (!c) return <td key={m} />;
                        const f = c.met_target / c.n;
                        return (
                          <td key={m} className="px-1 py-1">
                            <div className="h-9 grid place-items-center tnum border border-surface"
                              style={{ background: `rgba(31,95,168,${0.08 + 0.82 * f})`, color: f > 0.55 ? "white" : "#1c232a" }}
                              title={`${c.met_target}/${c.n} met target; ${c.worse_than_no_action} worse than no action`}>
                              {c.met_target}/{c.n}{c.worse_than_no_action > 0 && <span className="text-[11px] ml-1 opacity-90">({c.worse_than_no_action} harmful)</span>}
                            </div>
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>

          <div className="grid grid-cols-2 max-xl:grid-cols-1 gap-4">
            <Panel title="Causal discovery vs the true graph" note="Mean over seeds">
              <table className="w-full text-[13.5px]">
                <thead><tr className="text-left text-ink-2 border-b border-rule">
                  <th className="py-1.5 font-medium">Scenario</th><th className="font-medium text-right">PCMCI+ F1</th><th className="font-medium text-right">Granger F1</th>
                  <th className="font-medium text-right">PCMCI+ SHD</th><th className="font-medium text-right">Granger SHD</th>
                </tr></thead>
                <tbody>
                  {SCEN.map((s) => {
                    const p = d.discovery.find((r: any) => r.scenario === s && r.method === "pcmci+");
                    const g = d.discovery.find((r: any) => r.scenario === s && r.method === "granger");
                    if (!p || !g) return null;
                    return (
                      <tr key={s} className="border-b border-rule-soft">
                        <td className="py-1.5">{SCENARIO_NAMES[s]}</td>
                        <td className="text-right tnum">{num(parse(p.dir_f1)[0], 2)}</td><td className="text-right tnum text-ink-2">{num(parse(g.dir_f1)[0], 2)}</td>
                        <td className="text-right tnum">{num(parse(p.shd)[0], 1)}</td><td className="text-right tnum text-ink-2">{num(parse(g.shd)[0], 1)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </Panel>
            <Panel title="How close the model's estimates were" note="CausalTwin's fitted model vs real interventions">
              <table className="w-full text-[13.5px]">
                <thead><tr className="text-left text-ink-2 border-b border-rule">
                  <th className="py-1.5 font-medium">Scenario</th><th className="font-medium text-right">Ranking agreement</th>
                  <th className="font-medium text-right">Effect error</th><th className="font-medium text-right">Bias</th>
                </tr></thead>
                <tbody>
                  {d.effects.map((e: any) => (
                    <tr key={e.scenario} className="border-b border-rule-soft">
                      <td className="py-1.5">{SCENARIO_NAMES[e.scenario] ?? e.scenario}</td>
                      <td className="text-right tnum">{num(e.spearman, 2)}</td>
                      <td className="text-right tnum">{num(100 * e.effect_mae, 0)} pts</td>
                      <td className="text-right tnum">{e.bias > 0 ? "+" : ""}{num(100 * e.bias, 0)} pts</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="text-[12.5px] text-ink-2 mt-2">Ranking agreement is Spearman correlation between estimated and true risk across 10 actions (1 = same order).</p>
            </Panel>
          </div>
          <Note>Weak spots, reported as measured: under a regime shift the model learned from both regimes mixed together; with a hidden confounder (load not measured) no method reliably meets the target.
            Full tables: <code className="text-[12.5px]">{d.report}</code>.</Note>
        </div>
      )}
    </Page>
  );
}
