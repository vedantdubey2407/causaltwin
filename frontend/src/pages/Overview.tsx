import { useEffect, useRef, useState } from "react";
import { api, type Series } from "../api";
import { Button, ErrorNote, Note, Page, Panel, RiskScale, Stat, Working } from "../components/ui";
import { nice, niceAction, niceText, num, pct, useApp } from "../state";

const STATUS_VARS = ["temperature", "vibration", "degradation", "coolant_flow", "load", "fan_speed"];

export function Overview({ go }: { go: (r: any) => void }) {
  const { phase, data, rec, setRec, episode, recTarget } = useApp();
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [series, setSeries] = useState<Series | null>(null);
  const asked = useRef<string | null>(null);

  const run = () => {
    if (!data) return;
    asked.current = data.dataset_id;
    setBusy(true);
    setErr(null);
    api.recommend(data.dataset_id, { target: recTarget, max_actions: 2, knobs: null, history_check: true, verify: false, episode })
      .then((r) => setRec(r, recTarget))
      .catch((e) => setErr(e.message))
      .finally(() => setBusy(false));
  };

  useEffect(() => {
    if (phase !== "ready" || !data) return;
    api.series(data.dataset_id, 1, 240).then(setSeries).catch(() => setSeries(null));
    if (rec || asked.current === data.dataset_id) return;
    run();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase, data, rec]);

  const r = rec?.recommendation;
  return (
    <Page title={`Will the unit get through the next ${episode.horizon === 60 ? "hour" : episode.horizon === 120 ? "two hours" : `${episode.horizon} minutes`}?`}
      intro={<>Forecast: {episode.load}% production load on a {episode.ambient_temp} °C afternoon, for the next {episode.horizon} minutes.
        CausalTwin estimates the failure risk and the cheapest change that keeps it under {pct(recTarget)}.</>}>
      {phase !== "ready" && <Working text="Preparing the causal model…" />}
      {err && <ErrorNote>{err}</ErrorNote>}
      {busy && (
        <Panel>
          <Working text="Searching about 900 single and paired set-point changes for the cheapest one that keeps risk under the target. This takes 15–30 seconds." />
        </Panel>
      )}
      {r && (
        <div className="grid gap-5">
          <section className="bg-surface border border-rule-soft px-6 pt-5 pb-3">
            <p className="text-[14px] text-ink-2">{r.feasible ? "Recommended action" : "No searched action meets the target"}</p>
            <p className="text-[34px] leading-[1.15] font-semibold tracking-[-0.01em] mt-1 max-w-[30ch]">
              {r.best ? sentence(r.best.label) : `Closest option: ${niceAction(r.alternatives[0]?.label ?? "none")}`}
            </p>
            <RiskScale before={r.before.p_median} after={(r.best ?? r.alternatives[0])?.p_median}
              band={r.best ? [r.best.p_median, r.best.p_upper] : null} target={r.target}
              beforeLabel="No action" afterLabel={r.best ? "With action" : "Closest"} />
            <div className="grid grid-cols-4 max-md:grid-cols-2 gap-6 border-t border-rule-soft pt-4 pb-2">
              <Stat value={pct(r.before.p_median)} label="Estimated risk without action" tone="trip" />
              <Stat value={pct((r.best ?? r.alternatives[0])?.p_upper)} label="Upper estimate with the action (90th pct.)" tone="causal" />
              <Stat value={num((r.best ?? r.alternatives[0])?.cost, 0)} label="Cost (operator cost units)" />
              <Stat value={r.n_candidates.toLocaleString()} label="Candidate actions searched" />
            </div>
          </section>

          <div className="grid grid-cols-[1.3fr_1fr] max-lg:grid-cols-1 gap-5">
            <Panel title="Why this action" note={<button className="underline" onClick={() => go("recommend")}>Full explanation</button>}>
              <ul className="grid gap-2 text-[14.5px]">
                {r.explanation.slice(0, 3).map((e, i) => <li key={i} className="max-w-[75ch]">{niceText(e)}</li>)}
              </ul>
              {r.alternatives.length > 0 && r.best && (
                <p className="text-[13.5px] text-ink-2 mt-3">
                  Alternatives: {r.alternatives.map((a) => `${niceAction(a.label)} (cost ${num(a.cost, 0)})`).join("; ")}.
                </p>
              )}
            </Panel>
            <Panel title="Sensor readings now" note="Last reading, simulated">
              {series ? <SensorList s={series} /> : <Working text="Loading readings…" />}
            </Panel>
          </div>
          {r.warnings.filter((w) => w.startsWith("Regime change")).map((w, i) => <Note key={i} tone="amber">{niceText(w)}</Note>)}
          <Note>Estimates come from a causal model learned from sensor history alone. Use <button className="underline" onClick={() => go("whatif")}>What-if</button> to
            test other actions, and <button className="underline" onClick={() => go("seeing")}>Seeing vs doing</button> to apply each method's choice in the simulator.</Note>
        </div>
      )}
      {!r && !busy && phase === "ready" && <div className="mt-3"><Button onClick={run}>Find the cheapest safe action</Button></div>}
    </Page>
  );
}

function sentence(label: string) {
  return label.split(" + ").map((p) => {
    const [v, val] = p.split(" ");
    const x = Number(val);
    const verb = x > 0 ? "Raise" : "Lower";
    return `${verb} ${nice(v).toLowerCase()} by ${Math.abs(x)}`;
  }).join(" and ") + ".";
}

function SensorList({ s }: { s: Series }) {
  return (
    <table className="w-full text-[14px]">
      <tbody>
        {STATUS_VARS.filter((v) => v in s.latest).map((v) => {
          const val = s.latest[v];
          const lim = s.trip_limits[v];
          const frac = lim && val != null ? val / lim : null;
          const warn = frac != null && frac > 0.9;
          return (
            <tr key={v} className="border-b border-rule-soft last:border-0">
              <td className="py-1.5">{nice(v)}</td>
              <td className={`py-1.5 text-right figure text-[17px] ${warn ? "text-trip font-semibold" : ""}`}>{val == null ? "–" : num(val, v === "degradation" ? 2 : 1)}</td>
              <td className="py-1.5 pl-3 w-[45%]">
                {lim != null && frac != null ? (
                  <div className="flex items-center gap-2">
                    <div className="relative h-2 flex-1 bg-panel border border-rule-soft">
                      <div className={`absolute inset-y-0 left-0 ${warn ? "bg-trip" : "bg-ref"}`} style={{ width: `${Math.min(frac, 1) * 100}%` }} />
                    </div>
                    <span className="text-[12px] text-ink-2 tnum w-[70px]">trip at {lim}</span>
                  </div>
                ) : <span className="text-[12px] text-ink-2">no trip limit</span>}
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
