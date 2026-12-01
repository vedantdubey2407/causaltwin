import { useEffect, useState } from "react";
import { api, type EffectCheck as EC } from "../api";
import { Button, ErrorNote, Note, Panel, Working } from "./ui";
import { nice, useApp } from "../state";

const fmt = (x: number) => (Math.abs(x) >= 0.1 ? x.toFixed(2) : x.toPrecision(2));

/** DoWhy back-door adjusted effect vs naive association, with refutation tests. */
export function EffectCheck({ treatment, outcome, auto = false, title }: { treatment: string; outcome: string; auto?: boolean; title?: string }) {
  const { data, phase, spec } = useApp();
  const [r, setR] = useState<EC | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const unitOut = spec?.variables.find((v) => v.name === outcome)?.unit ?? "";
  const unitIn = spec?.variables.find((v) => v.name === treatment)?.unit ?? "";
  const run = async () => {
    if (!data) return;
    setBusy(true); setErr(null);
    try { setR(await api.effectCheck(data.dataset_id, treatment, outcome)); } catch (e: any) { setErr(e.message); } finally { setBusy(false); }
  };
  useEffect(() => { setR(null); if (auto && phase === "ready") run(); /* eslint-disable-next-line */ }, [treatment, outcome, phase, data?.dataset_id]);

  return (
    <Panel title={title ?? `Does ${nice(treatment).toLowerCase()} really change ${nice(outcome).toLowerCase()}?`}
      note="DoWhy effect estimate with refutation tests">
      {!r && !busy && !auto && <Button kind="quiet" onClick={run} disabled={phase !== "ready"}>Check this effect</Button>}
      {busy && <Working text="Estimating the adjusted effect and running three refutation tests…" />}
      {err && <ErrorNote>{err}</ErrorNote>}
      {r && (
        <div className="grid gap-3 text-[14px]">
          <div className="grid grid-cols-2 gap-4">
            <div>
              <div className="figure text-[26px] font-semibold text-ref leading-none">{r.naive_effect > 0 ? "+" : ""}{fmt(r.naive_effect)}</div>
              <div className="text-[13px] text-ink-2 mt-1">Naive association: {unitOut} per {unitIn} (what history shows)</div>
            </div>
            <div>
              <div className="figure text-[26px] font-semibold text-causal leading-none">{r.adjusted_effect > 0 ? "+" : ""}{fmt(r.adjusted_effect)}</div>
              <div className="text-[13px] text-ink-2 mt-1">Adjusted for its discovered causes: {unitOut} per {unitIn}</div>
            </div>
          </div>
          <p className="text-[13.5px]">Average {nice(outcome).toLowerCase()} over the next {r.horizon_minutes} minutes, per unit of {nice(treatment).toLowerCase()}.
            Adjusted for: {r.adjusted_for.length ? r.adjusted_for.map((a) => { const [v, , , l] = a.split(" "); return `${nice(v)} (${l === "0" ? "same minute" : `${l} min before`})`; }).join(", ") : "nothing (no discovered causes)"}.</p>
          {Math.abs(r.adjusted_effect) < 0.25 * Math.abs(r.naive_effect) && (
            <Note tone="amber">Most of the association disappears once its causes are held fixed: it was mainly confounding, not an effect.</Note>
          )}
          <table className="w-full text-[13px]">
            <thead><tr className="text-left text-ink-2 border-b border-rule"><th className="py-1 font-medium">Refutation test</th><th className="font-medium">Expect</th><th className="font-medium text-right">New estimate</th><th className="font-medium text-right">Result</th></tr></thead>
            <tbody>
              {r.refutations.map((x) => (
                <tr key={x.test} className="border-b border-rule-soft">
                  <td className="py-1 capitalize">{x.test}</td><td className="text-ink-2">{x.rule}</td>
                  <td className="text-right tnum">{fmt(x.new_effect)}</td>
                  <td className={`text-right ${x.passed ? "" : "text-amber font-medium"}`}>{x.passed ? "passed" : "not passed"}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="text-[12.5px] text-ink-2">{r.caveat} Refutation tests check robustness, not whether the graph is right.</p>
        </div>
      )}
    </Panel>
  );
}
