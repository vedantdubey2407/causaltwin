import { useEffect, useState } from "react";
import { api, pollJob, type CompareRow } from "../api";
import { EffectCheck } from "../components/EffectCheck";
import { Button, ErrorNote, Page, Panel, TruthTag, Working } from "../components/ui";
import { nice, niceAction, num, pct, useApp } from "../state";

type Seen = { variable: string; p_fail_when_low: number; p_fail_when_high: number; difference: number; correlation: number };
const ORDER = ["CausalTwin", "CausalTwin (no history check)", "B1 what-if (all sensors)", "B2 SHAP (all sensors)",
  "B1 what-if (drivers)", "B2 SHAP (drivers)", "No action", "Oracle single knob"];
const ABOUT: Record<string, string> = {
  "CausalTwin": "Causal graph + fitted model + history check",
  "CausalTwin (no history check)": "Same, without calibrating to history",
  "B1 what-if (all sensors)": "XGBoost on all sensors; change the knob's input, keep the rest as observed",
  "B2 SHAP (all sensors)": "Move the knob SHAP says matters most, in SHAP's direction",
  "B1 what-if (drivers)": "XGBoost on knobs and external drivers only",
  "B2 SHAP (drivers)": "SHAP-guided, knobs and drivers only",
  "No action": "Reference",
  "Oracle single knob": "Cheapest single change that truly works; found with the simulator, unavailable to any method",
};

export function SeeingDoing() {
  const { data, phase, episode } = useApp();
  const [seen, setSeen] = useState<Seen[] | null>(null);
  const [rows, setRows] = useState<CompareRow[] | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const target = 0.2;

  useEffect(() => {
    if (phase !== "ready" || !data) return;
    setRows(null);
    api.seeing(data.dataset_id).then((r) => setSeen(r.rows)).catch((e) => setErr(e.message));
  }, [phase, data]);

  const run = async () => {
    if (!data) return;
    setBusy(true); setErr(null); setElapsed(0);
    try {
      const { job_id } = await api.compare(data.dataset_id, target, episode);
      const res = await pollJob<{ rows: CompareRow[] }>(job_id, (j) => setElapsed(j.elapsed));
      setRows(res.rows.sort((a, b) => ORDER.indexOf(a.method) - ORDER.indexOf(b.method)));
    } catch (e: any) { setErr(e.message); } finally { setBusy(false); }
  };
  const base = rows?.find((r) => r.method === "No action");
  const maxSeen = Math.max(...(seen ?? []).map((s) => s.p_fail_when_high), 0.01);

  return (
    <Page title="Seeing vs doing"
      intro="History shows which readings come before failures. That is seeing. What a change actually does is doing. Correlation-based tools act on the first; CausalTwin estimates the second.">
      {err && <ErrorNote>{err}</ErrorNote>}
      <div className="grid grid-cols-[1fr_1.35fr] max-xl:grid-cols-1 gap-4 items-start">
        <Panel title="Seeing: failures after high vs low readings" note="Top vs bottom quarter of each variable, simulated history">
          {!seen && <Working text="Reading history…" />}
          {seen && (
            <table className="w-full text-[13.5px]">
              <thead><tr className="text-left text-ink-2 border-b border-rule">
                <th className="py-1.5 font-medium">When this was…</th><th className="font-medium">low</th><th className="font-medium">high</th>
              </tr></thead>
              <tbody>
                {seen.slice(0, 9).map((s) => (
                  <tr key={s.variable} className={`border-b border-rule-soft ${s.variable === "fan_speed" ? "bg-amber-soft" : ""}`}>
                    <td className="py-1.5">{nice(s.variable)}</td>
                    <td className="w-[28%]"><Bar v={s.p_fail_when_low} max={maxSeen} /></td>
                    <td className="w-[28%]"><Bar v={s.p_fail_when_high} max={maxSeen} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          <p className="text-[13.5px] mt-3 max-w-[60ch]">Fan speed is among the strongest warning signs: failures followed high fan speed far more often.
            That is because a controller raises the fan when the machine is already hot. Lowering the fan does not help; it removes cooling.</p>
        </Panel>
        <div className="xl:col-start-1 xl:row-start-2">
          <EffectCheck treatment="fan_speed" outcome="temperature" auto title="Holding the causes fixed: does a higher fan heat the machine?" />
        </div>

        <Panel title="Doing: each method's choice, applied in the simulator" note={`Same episode, target ${pct(target)}`}>
          {!rows && !busy && (
            <div className="grid gap-3 justify-items-start">
              <p className="text-[14px] max-w-[62ch]">Each method picks its action for the forecast episode from the same options, costs and target.
                Then every chosen action is executed in the ground-truth simulator, 400 times, to measure what really happens.</p>
              <Button onClick={run} disabled={phase !== "ready"}>Run the comparison</Button>
            </div>
          )}
          {busy && <Working text={`Training the correlation-based baselines and testing every method's choice… ${Math.round(elapsed)} s (usually 40–90 s)`} />}
          {rows && base && (
            <>
              <table className="w-full text-[13.5px]">
                <thead><tr className="text-left text-ink-2 border-b border-rule">
                  <th className="py-1.5 font-medium">Method</th><th className="font-medium">Chose</th>
                  <th className="font-medium text-right">Cost</th><th className="font-medium">True failure risk <TruthTag /></th>
                </tr></thead>
                <tbody>
                  {rows.map((r) => {
                    const harm = r.true_p > base.true_hi && !["No action", "Oracle single knob"].includes(r.method);
                    return (
                      <tr key={r.method} className={`border-b border-rule-soft align-top ${r.method === "CausalTwin" ? "bg-causal-soft/60" : ""}`}>
                        <td className="py-1.5 pr-2"><div className="font-medium">{r.method}</div><div className="text-[12px] text-ink-2">{ABOUT[r.method]}</div></td>
                        <td className="py-1.5 pr-2">{r.action === "no action" ? "Nothing" : niceAction(r.action)}</td>
                        <td className="py-1.5 text-right tnum pr-3">{num(r.cost, 1)}</td>
                        <td className="py-1.5 w-[30%]">
                          <Bar v={r.true_p} max={1} target={target} tone={harm ? "trip" : r.method === "CausalTwin" ? "causal" : "ref"} />
                          <div className={`text-[12px] ${harm ? "text-trip font-medium" : "text-ink-2"}`}>
                            {harm ? "Worse than doing nothing" : r.true_p <= target ? "Meets target" : "Misses target"}
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              <p className="text-[12.5px] text-ink-2 mt-3">One dataset and one episode. For results over many held-out cases, see Evaluation.</p>
              <div className="mt-3"><Button kind="quiet" onClick={run}>Run again</Button></div>
            </>
          )}
        </Panel>
      </div>
    </Page>
  );
}

function Bar({ v, max, target, tone = "ref" }: { v: number; max: number; target?: number; tone?: "ref" | "trip" | "causal" }) {
  const c = tone === "trip" ? "bg-trip" : tone === "causal" ? "bg-causal" : "bg-ref";
  return (
    <div className="flex items-center gap-2">
      <div className="relative h-2.5 flex-1 bg-panel border border-rule-soft">
        <div className={`absolute inset-y-0 left-0 ${c}`} style={{ width: `${Math.min(v / max, 1) * 100}%` }} />
        {target != null && <div className="absolute -top-1 -bottom-1 border-l border-dashed border-ink" style={{ left: `${(target / max) * 100}%` }} />}
      </div>
      <span className="tnum w-10 text-right">{pct(v)}</span>
    </div>
  );
}
