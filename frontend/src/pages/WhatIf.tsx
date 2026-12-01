import { useState } from "react";
import { Area, ComposedChart, CartesianGrid, Legend, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, type SimResult } from "../api";
import { EffectCheck } from "../components/EffectCheck";
import { Button, ErrorNote, Note, Page, Panel, RiskScale, Toggle, TruthTag, Working } from "../components/ui";
import { nice, niceAction, num, pct, useApp } from "../state";

const PRESETS = [
  { label: "Lower the fan by 30", a: { variable: "fan_speed", kind: "shift", value: -30 } },
  { label: "Raise pump speed by 20", a: { variable: "pump_speed", kind: "shift", value: 20 } },
  { label: "Cut load by 10", a: { variable: "load", kind: "shift", value: -10 } },
  { label: "Force the acoustic sensor to 40 dB", a: { variable: "acoustic_emission", kind: "set", value: 40 } },
];

export function WhatIf() {
  const { data, discovered, spec, episode, phase } = useApp();
  const [variable, setVariable] = useState("pump_speed");
  const [kind, setKind] = useState("shift");
  const [value, setValue] = useState(20);
  const [verify, setVerify] = useState(false);
  const [res, setRes] = useState<SimResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const vars = (discovered?.model ?? []).map((m) => m.variable);
  const knobs = new Set(spec?.actionable.map((a) => a.name));
  const ordered = [...vars.filter((v) => knobs.has(v)), ...vars.filter((v) => !knobs.has(v))];

  const run = async (a?: { variable: string; kind: string; value: number }) => {
    if (!data) return;
    const act = a ?? { variable, kind, value };
    if (a) { setVariable(a.variable); setKind(a.kind); setValue(a.value); }
    setBusy(true); setErr(null);
    try { setRes(await api.simulate(data.dataset_id, [act], episode, verify)); }
    catch (e: any) { setErr(e.message); }
    finally { setBusy(false); }
  };

  const c = res?.calibrated;
  return (
    <Page title="What-if" intro={<>Change one variable and see what the causal model predicts for the next {episode.horizon} minutes of the forecast episode.
      This is P(failure | do(change)): the change is pushed through the causal links, not just looked up in history.</>}>
      {phase !== "ready" && <Working text="Preparing the causal model…" />}
      <Panel>
        <form className="flex flex-wrap items-end gap-4" onSubmit={(e) => { e.preventDefault(); run(); }}>
          <label className="grid gap-1 text-[13px] text-ink-2">Variable
            <select value={variable} onChange={(e) => setVariable(e.target.value)} className="h-9 px-2 bg-surface border border-rule text-ink text-[14px] min-w-[220px]">
              {ordered.map((v) => <option key={v} value={v}>{nice(v)}{knobs.has(v) ? " (set-point)" : ""}</option>)}
            </select>
          </label>
          <label className="grid gap-1 text-[13px] text-ink-2">Change
            <select value={kind} onChange={(e) => setKind(e.target.value)} className="h-9 px-2 bg-surface border border-rule text-ink text-[14px]">
              <option value="shift">Shift by</option><option value="set">Hold at</option>
            </select>
          </label>
          <label className="grid gap-1 text-[13px] text-ink-2">Value
            <input type="number" value={value} onChange={(e) => setValue(Number(e.target.value))} className="h-9 w-24 px-2 bg-surface border border-rule text-ink tnum" />
          </label>
          <Button type="submit" disabled={busy || phase !== "ready"}>Run what-if</Button>
          <div className="ml-auto max-w-[320px]"><Toggle checked={verify} onChange={setVerify} label="Also check in the real simulator" hint="Ground truth, shown for evaluation only" /></div>
        </form>
        <div className="flex flex-wrap gap-2 mt-3 text-[13px]">
          <span className="text-ink-2 py-1">Try:</span>
          {PRESETS.map((p) => (
            <button key={p.label} className="px-2.5 py-1 border border-rule hover:border-ink-2 bg-surface" onClick={() => run(p.a)} disabled={busy}>{p.label}</button>
          ))}
        </div>
      </Panel>
      <div className="mt-4 grid gap-4">
        {busy && <Working text="Simulating 300 futures with and without the change, plus 10 refitted models for uncertainty…" />}
        {err && <ErrorNote>{err}</ErrorNote>}
        {res && !busy && (
          <>
            <Panel title={`Effect of: ${niceAction(res.actions)}`}
              note={c ? "Median over 10 refitted models; band = 10th to 90th percentile" : undefined}>
              <RiskScale before={c?.no_action.median ?? res.estimate.no_action.p} after={c?.with_action.median ?? res.estimate.with_action.p}
                band={c ? [c.with_action.p10, c.with_action.p90] : null} />
              <p className="text-[15px]">
                {verdict(c ? c.with_action.median - c.no_action.median : res.estimate.risk_change)}
              </p>
              {Object.entries(res.paths).map(([v, p]) => (
                <p key={v} className="text-[13.5px] text-ink-2 mt-2">
                  {p.length ? <>Causal paths from {nice(v).toLowerCase()} to a trip limit: {p.slice(0, 3).map((x) => x.split(" → ").map(nice).join(" → ")).join("; ")}.</>
                    : <>{nice(v)} has no causal path to any trip limit in the discovered graph, so changing it cannot change the risk.</>}
                </p>
              ))}
              {c?.calibration && c.calibration[0] !== 0 && <div className="mt-3"><Note>The model predicted fewer failures than history shows in similar conditions, so its risk scale was calibrated to history.</Note></div>}
            </Panel>
            <Panel title="Machine temperature during the episode" note="Line = average of simulated futures; band = 10–90% with the change">
              <TrajChart res={res} v="temperature" />
            </Panel>
            {knobs.has(res.actions.split(" ")[0]) && <EffectCheck treatment={res.actions.split(" ")[0]} outcome="temperature" />}
            {res.ground_truth_check && (
              <Panel tone="truth" title={<span className="flex items-center gap-2">Check in the real simulator <TruthTag /></span>}>
                <p className="text-[14.5px]">True failure risk: {pct(res.ground_truth_check.no_action.p)} without the change,
                  {" "}{pct(res.ground_truth_check.with_action.p)} with it ({res.ground_truth_check.risk_change > 0 ? "+" : ""}{num(100 * res.ground_truth_check.risk_change, 0)} points).</p>
                <p className="text-[12.5px] text-ink-2 mt-1">{res.ground_truth_check.label}</p>
              </Panel>
            )}
          </>
        )}
      </div>
    </Page>
  );
}

function verdict(d: number) {
  if (Math.abs(d) < 0.005) return "No estimated change in failure risk.";
  return d < 0 ? `Estimated failure risk falls by ${num(-100 * d, 0)} percentage points.` : `Estimated failure risk rises by ${num(100 * d, 0)} percentage points. This change makes things worse.`;
}

function TrajChart({ res, v }: { res: SimResult; v: string }) {
  const tr = res.trajectories.variables[v];
  if (!tr) return null;
  const rows = res.trajectories.t.map((t, i) => ({ t, base: tr.no_action.mean[i], act: tr.with_action.mean[i], band: [tr.with_action.p10[i], tr.with_action.p90[i]] }));
  const lim = res.trajectories.trip_limits[v];
  return (
    <div className="h-[240px]">
      <ResponsiveContainer>
        <ComposedChart data={rows} margin={{ top: 8, right: 12, bottom: 0, left: -6 }}>
          <CartesianGrid stroke="#e1e5e8" vertical={false} />
          <XAxis dataKey="t" type="number" domain={["dataMin", "dataMax"]} tickFormatter={(x) => `${x} min`} tick={{ fontSize: 11, fill: "#5a6570" }} stroke="#b9c0c6" />
          <YAxis tick={{ fontSize: 11, fill: "#5a6570" }} stroke="#b9c0c6" domain={["auto", "auto"]} width={44} />
          <ReferenceLine x={0} stroke="#1c232a" strokeDasharray="3 3" label={{ value: "episode starts", position: "insideTopLeft", fontSize: 11 }} />
          {lim != null && <ReferenceLine y={lim} stroke="#c21f32" strokeDasharray="4 3" label={{ value: `trip ${lim}`, position: "insideTopRight", fontSize: 11, fill: "#c21f32" }} />}
          <Area dataKey="band" stroke="none" fill="#dbe7f5" isAnimationActive={false} name="10–90% with change" />
          <Line dataKey="base" stroke="#8a939c" strokeWidth={2} dot={false} isAnimationActive={false} name="No change" />
          <Line dataKey="act" stroke="#1f5fa8" strokeWidth={2} dot={false} isAnimationActive={false} name="With change" />
          <Tooltip formatter={(x: any) => (Array.isArray(x) ? `${num(x[0])}–${num(x[1])}` : num(x))} labelFormatter={(x: number) => `${x} min`} contentStyle={{ fontSize: 12 }} />
          <Legend wrapperStyle={{ fontSize: 12 }} />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}
