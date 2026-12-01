import { useEffect, useState } from "react";
import { CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, type Dynamic as D } from "../api";
import { Button, ErrorNote, Note, Panel, Working } from "./ui";
import { nice, useApp } from "../state";

const LINE_COLORS = ["#1f5fa8", "#1c232a", "#8a939c"];
const lagText = (l: number) => (l === 0 ? "same minute" : `after ${l} min`);
/** "pump_speed->coolant_flow@0" -> "Coolant pump speed → Coolant flow (same minute)" */
const linkName = (k: string) => {
  const [pair, lag] = k.split("@");
  return pair.split("->").map(nice).join(" → ") + (lag != null ? ` (${lagText(Number(lag))})` : "");
};

/** Link strength over time and the regime-change test. */
export function DynamicPanel({ onData }: { onData?: (d: D) => void }) {
  const { data, phase, relearn, adapted } = useApp();
  const [d, setD] = useState<D | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    if (phase !== "ready" || !data) return;
    api.dynamic(data.dataset_id).then((x) => { setD(x); onData?.(x); }).catch((e) => setErr(e.message));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase, data]);

  const rows = d?.timeline.map((w) => ({ t: w.mid / 60, ...Object.fromEntries(d.tracked_links.map((k) => [k, w.coef[k]])) })) ?? [];
  const c = d?.change;
  return (
    <Panel title="Is the plant changing?" note="Link strengths re-estimated on overlapping 42-hour windows">
      {err && <ErrorNote>{err}</ErrorNote>}
      {!d && !err && <Working text="Testing every link for a change in strength…" />}
      {d && c && (
        <div className="grid grid-cols-[1.4fr_1fr] max-lg:grid-cols-1 gap-5">
          <div className="h-[230px]">
            <ResponsiveContainer>
              <LineChart data={rows} margin={{ top: 8, right: 12, bottom: 0, left: -6 }}>
                <CartesianGrid stroke="#e1e5e8" vertical={false} />
                <XAxis dataKey="t" type="number" domain={["dataMin", "dataMax"]} tickFormatter={(x) => `${Math.round(x)} h`} tick={{ fontSize: 11, fill: "#5a6570" }} stroke="#b9c0c6" />
                <YAxis tick={{ fontSize: 11, fill: "#5a6570" }} stroke="#b9c0c6" width={48} />
                {c.detected && c.change_at != null && (
                  <ReferenceLine x={c.change_at / 60} stroke="#c98a00" strokeDasharray="4 3" label={{ value: "change detected", position: "insideTopLeft", fontSize: 11, fill: "#8a6000" }} />
                )}
                {d.tracked_links.map((k, i) => (
                  <Line key={k} dataKey={k} name={linkName(k)} stroke={LINE_COLORS[i % 3]} strokeWidth={2} dot={{ r: 3 }} isAnimationActive={false} />
                ))}
                <Tooltip formatter={(x: number) => x?.toFixed(3)} labelFormatter={(x: number) => `window centred at hour ${x.toFixed(0)}`} contentStyle={{ fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div className="grid gap-3 content-start text-[14px]">
            {c.detected ? (
              <>
                <p className="font-medium">A change was detected around hour {Math.round((c.change_at ?? 0) / 60)}.</p>
                <ul className="grid gap-1 text-[13.5px]">
                  {c.links.slice(0, 3).map((l) => (
                    <li key={`${l.source}${l.target}${l.lag}`}>{linkName(`${l.source}->${l.target}@${l.lag}`)}: strength {l.before.toFixed(2)} before, {l.after.toFixed(2)} after</li>
                  ))}
                </ul>
                <Note tone="amber">Forecasts for conditions the plant has not seen since the change are less reliable. Re-learning from recent data helps only if that data covers similar conditions.</Note>
                <Button kind={adapted ? "quiet" : "primary"} onClick={() => relearn(!adapted)} disabled={phase !== "ready"}>
                  {adapted ? "Learn from the full history again" : "Learn only from data since the change"}
                </Button>
                {adapted && <p className="text-[13px] text-causal">The causal model now uses only data since the change.</p>}
              </>
            ) : (
              <p>No link changed strength enough to signal a new regime. The causal structure looks stable over this history.</p>
            )}
            <p className="text-[12.5px] text-ink-2">Tested from sensor data only: each link's strength is compared before and after every candidate split.</p>
          </div>
        </div>
      )}
    </Panel>
  );
}
