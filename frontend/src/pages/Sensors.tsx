import { useEffect, useMemo, useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceArea, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, type Series } from "../api";
import { ErrorNote, Page, Panel, Working } from "../components/ui";
import { nice, num, useApp } from "../state";

const VARS = [
  { v: "temperature", unit: "°C" }, { v: "coolant_flow", unit: "L/min" }, { v: "vibration", unit: "mm/s" },
  { v: "coolant_pressure", unit: "bar" }, { v: "load", unit: "%" }, { v: "degradation", unit: "index" },
];

export function Sensors() {
  const { data, phase } = useApp();
  const [s, setS] = useState<Series | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    if (phase !== "ready" || !data) return;
    setS(null);
    api.series(data.dataset_id, 5, 3000).then(setS).catch((e) => setErr(e.message));
  }, [phase, data]);

  const rows = useMemo(() => s ? s.t.map((t, i) => {
    const r: Record<string, number | null> = { t: t / 60 };
    for (const k of Object.keys(s.series)) r[k] = s.series[k][i];
    return r;
  }) : [], [s]);
  const fouled = useMemo(() => {
    if (!s?.regime) return null;
    const i = s.regime.fouled.indexOf(true);
    return i >= 0 ? s.t[i] / 60 : null;
  }, [s]);

  return (
    <Page title="Sensor history" intro="The last 50 hours of the simulated plant history the causal model was learned from (one point every 5 minutes). Dashed red lines are trip limits.">
      {err && <ErrorNote>{err}</ErrorNote>}
      {!s && !err && <Working text="Loading sensor history…" />}
      {fouled != null && (
        <p className="text-[13.5px] mb-3">The shaded period is after the coolant line fouled (a regime shift known only to the simulator; shown here for the demo).</p>
      )}
      {s && (
        <div className="grid grid-cols-2 max-lg:grid-cols-1 gap-4">
          {VARS.filter((x) => x.v in s.series).map(({ v, unit }) => (
            <Panel key={v} title={nice(v)} note={`${unit}${s.latest[v] != null ? `, now ${num(s.latest[v], v === "degradation" ? 2 : 1)}` : ""}`}>
              <div className="h-[170px]">
                <ResponsiveContainer>
                  <LineChart data={rows} margin={{ top: 6, right: 8, bottom: 0, left: -8 }}>
                    <CartesianGrid stroke="#e1e5e8" vertical={false} />
                    <XAxis dataKey="t" type="number" domain={["dataMin", "dataMax"]} tickFormatter={(x) => `${Math.round(x)} h`}
                      tick={{ fontSize: 11, fill: "#5a6570" }} stroke="#b9c0c6" />
                    <YAxis tick={{ fontSize: 11, fill: "#5a6570" }} stroke="#b9c0c6" width={44} domain={["auto", "auto"]} />
                    {fouled != null && <ReferenceArea x1={fouled} fill="#ece8f3" fillOpacity={0.8} />}
                    {s.trip_limits[v] != null && <ReferenceLine y={s.trip_limits[v]} stroke="#c21f32" strokeDasharray="4 3"
                      label={{ value: `trip ${s.trip_limits[v]}`, position: "insideTopRight", fontSize: 11, fill: "#c21f32" }} />}
                    <Tooltip formatter={(x: number) => [num(x, v === "degradation" ? 3 : 1), nice(v)]}
                      labelFormatter={(x: number) => `hour ${x.toFixed(1)}`} contentStyle={{ fontSize: 12 }} />
                    <Line dataKey={v} stroke="#1c232a" strokeWidth={1.5} dot={false} isAnimationActive={false} connectNulls={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Panel>
          ))}
        </div>
      )}
    </Page>
  );
}
