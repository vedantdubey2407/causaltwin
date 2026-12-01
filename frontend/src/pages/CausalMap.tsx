import { useEffect, useMemo, useState } from "react";
import { Background, Handle, MarkerType, Position, ReactFlow, type Edge as RFEdge, type Node as RFNode, type NodeProps } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { api, type Dynamic, type Edge, type GraphWithTruth } from "../api";
import { DynamicPanel } from "../components/Dynamic";
import { ErrorNote, Note, Page, Panel, Toggle, TruthTag, Working } from "../components/ui";
import { nice, num, pct, useApp } from "../state";

// Schematic columns, left to right: what drives the unit -> what operators set -> process -> machine state -> symptoms.
const COLUMNS: { title: string; vars: string[] }[] = [
  { title: "External drivers", vars: ["ambient_temp", "load", "humidity"] },
  { title: "Operator set-points", vars: ["pump_speed", "fan_speed", "lube_rate"] },
  { title: "Process", vars: ["coolant_flow", "coolant_pressure", "coolant_outlet_temp", "motor_current"] },
  { title: "Machine state", vars: ["temperature", "vibration", "degradation"] },
  { title: "Symptom sensors", vars: ["oil_temp", "acoustic_emission"] },
];
const COL_W = 236, ROW_H = 96, TOP = 44;

type NodeData = { label: string; unit: string; knob: boolean; trip: number | null; observed: boolean; lit: boolean; dim: boolean; selected: boolean };

function VarNode({ data }: NodeProps<RFNode<NodeData>>) {
  const d = data;
  return (
    <div className={`w-[158px] px-2.5 py-1.5 bg-surface border text-left ${d.selected ? "border-ink border-2" : d.lit ? "border-causal border-2" : "border-rule"} ${d.dim ? "opacity-35" : ""} ${!d.observed ? "border-dashed opacity-60" : ""}`}
      style={{ boxShadow: d.knob ? "inset 4px 0 0 var(--color-causal)" : undefined }}>
      <Handle type="target" position={Position.Left} className="!bg-ink-2 !w-1.5 !h-1.5 !border-0" />
      <div className="text-[13.5px] font-medium leading-tight">{d.label}</div>
      <div className="text-[11.5px] text-ink-2 mt-0.5">
        {!d.observed ? "not measured" : d.trip != null ? <span className="text-trip">trips above {d.trip} {d.unit}</span> : d.knob ? "set-point you can change" : d.unit}
      </div>
      <Handle type="source" position={Position.Right} className="!bg-ink-2 !w-1.5 !h-1.5 !border-0" />
    </div>
  );
}
function ColumnTitle({ data }: NodeProps<RFNode<{ label: string }>>) {
  return <div className="w-[158px] text-[12.5px] text-ink-2 border-b border-rule pb-1">{data.label}</div>;
}
const nodeTypes = { v: VarNode, col: ColumnTitle };

export function CausalMap() {
  const { data, discovered, spec, phase } = useApp();
  const [truth, setTruth] = useState(false);
  const [g, setG] = useState<GraphWithTruth | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [sel, setSel] = useState<string | null>("pump_speed");
  const [dyn, setDyn] = useState<Dynamic | null>(null);

  useEffect(() => {
    if (phase !== "ready" || !data) return;
    api.graph(data.dataset_id, truth).then(setG).catch((e) => setErr(e.message));
  }, [phase, data, truth, discovered]);

  const graph = g?.graph;
  const observed = new Set(data?.observed_variables ?? []);
  const specVar = (v: string) => spec?.variables.find((x) => x.name === v);

  // causal paths from the selected variable to the trip variables (discovered, directed edges only)
  const lit = useMemo(() => {
    const out = new Set<string>(); const litEdges = new Set<string>();
    if (!graph || !sel) return { nodes: out, edges: litEdges };
    const trips = new Set(graph.nodes.filter((n) => n.trip_variable).map((n) => n.id));
    const adj = new Map<string, Edge[]>();
    graph.edges.filter((e) => e.kind === "directed").forEach((e) => adj.set(e.source, [...(adj.get(e.source) ?? []), e]));
    const walk = (v: string, path: string[], edges: string[]) => {
      if (path.length > 5) return;
      if (trips.has(v) && path.length > 1) { path.forEach((p) => out.add(p)); edges.forEach((x) => litEdges.add(x)); }
      for (const e of adj.get(v) ?? []) if (!path.includes(e.target)) walk(e.target, [...path, e.target], [...edges, `${e.source}>${e.target}>${e.lag}`]);
    };
    walk(sel, [sel], []);
    return { nodes: out, edges: litEdges };
  }, [graph, sel]);

  const truthSum = useMemo(() => new Set((g?.ground_truth?.edges ?? []).map((e) => `${e.source}>${e.target}`)), [g]);
  const foundSum = useMemo(() => new Set((graph?.edges ?? []).flatMap((e) => e.kind === "directed" ? [`${e.source}>${e.target}`] : [`${e.source}>${e.target}`, `${e.target}>${e.source}`])), [graph]);

  const { nodes, edges } = useMemo(() => {
    if (!graph) return { nodes: [] as RFNode[], edges: [] as RFEdge[] };
    const nodes: RFNode[] = [];
    COLUMNS.forEach((c, ci) => {
      nodes.push({ id: `col${ci}`, type: "col", position: { x: ci * COL_W, y: 0 }, data: { label: c.title }, draggable: false, selectable: false });
      c.vars.forEach((v, ri) => {
        const sv = specVar(v);
        nodes.push({ id: v, type: "v", position: { x: ci * COL_W, y: TOP + ri * ROW_H + (ci % 2) * 26 },
          data: { label: nice(v), unit: sv?.unit ?? "", knob: !!sv?.actionable, trip: sv?.trip_limit ?? null, observed: observed.has(v),
            lit: lit.nodes.has(v), dim: !!sel && lit.nodes.size > 0 && !lit.nodes.has(v) && v !== sel, selected: v === sel } });
      });
    });
    const edges: RFEdge[] = graph.edges.map((e, i) => {
      const key = `${e.source}>${e.target}>${e.lag}`;
      const isLit = lit.edges.has(key);
      const wrong = truth && g?.ground_truth && !truthSum.has(`${e.source}>${e.target}`) && !(e.kind !== "directed" && truthSum.has(`${e.target}>${e.source}`));
      const color = wrong ? "#c98a00" : isLit ? "#1f5fa8" : "#5a6570";
      return {
        id: `e${i}`, source: e.source, target: e.target, type: "default",
        label: isLit || wrong || e.kind !== "directed"
          ? (wrong ? "not real" : e.kind !== "directed" ? "direction unknown" : e.lag === 0 ? "same minute" : `${e.lag} min later`) : undefined,
        labelStyle: { fontSize: 10.5, fill: color }, labelBgStyle: { fill: "#f6f7f8" }, labelShowBg: true,
        style: { stroke: color, strokeWidth: 1 + 3 * Math.min(Math.abs(e.strength), 1), strokeDasharray: e.kind !== "directed" ? "5 4" : wrong ? "2 3" : undefined,
          opacity: sel && lit.nodes.size > 0 && !isLit && !wrong ? 0.25 : 1 },
        markerEnd: e.kind === "directed" ? { type: MarkerType.ArrowClosed, color, width: 14, height: 14 } : undefined,
      };
    });
    if (truth && g?.ground_truth) {
      g.ground_truth.edges.filter((e) => !foundSum.has(`${e.source}>${e.target}`)).forEach((e, i) => edges.push({
        id: `m${i}`, source: e.source, target: e.target, type: "default", label: "missed",
        labelStyle: { fontSize: 10, fill: "#c21f32" }, labelBgStyle: { fill: "#f6f7f8" }, labelShowBg: true,
        style: { stroke: "#c21f32", strokeWidth: 1.5, strokeDasharray: "2 4" }, markerEnd: { type: MarkerType.ArrowClosed, color: "#c21f32", width: 12, height: 12 },
      }));
    }
    return { nodes, edges };
  }, [graph, lit, sel, truth, g, truthSum, foundSum, spec, data]);

  const inspect = graph && sel ? {
    causes: graph.edges.filter((e) => e.target === sel || (e.kind !== "directed" && e.source === sel)),
    effects: graph.edges.filter((e) => e.source === sel && e.kind === "directed"),
    model: discovered?.model.find((m) => m.variable === sel),
  } : null;
  const m = g?.ground_truth?.metrics;

  return (
    <Page title="Causal map" intro="Arrows show what the engine found causes what, learned from sensor history only. Select a variable to light up its paths to the trip limits.">
      {err && <ErrorNote>{err}</ErrorNote>}
      {!graph && !err && <Working text="Loading the discovered graph…" />}
      {graph && (
        <div className="grid gap-4">
          <div className="bg-surface border border-rule-soft h-[500px]">
            <ReactFlow nodes={nodes} edges={edges} nodeTypes={nodeTypes} fitView fitViewOptions={{ padding: 0.04 }}
              nodesDraggable={false} nodesConnectable={false} minZoom={0.4} maxZoom={1.6}
              onNodeClick={(_, n) => n.type === "v" && setSel(n.id === sel ? null : n.id)} onPaneClick={() => setSel(null)}
              proOptions={{ hideAttribution: false }}>
              <Background color="#dfe3e6" gap={24} size={1} />
            </ReactFlow>
          </div>
          <div className="grid grid-cols-3 max-lg:grid-cols-1 gap-4 items-start">
            <Panel title={sel ? nice(sel) : "Select a variable"}>
              {!inspect && <p className="text-[14px] text-ink-2">Click any box in the map.</p>}
              {inspect && sel && (
                <div className="grid gap-3 text-[13.5px]">
                  <p className="text-ink-2">{specVar(sel)?.description}</p>
                  <div>
                    <div className="font-medium mb-1">Caused by</div>
                    {inspect.causes.length ? <EdgeList edges={inspect.causes} pick={(e) => (e.target === sel ? e.source : e.target)} stability={dyn?.stability} /> : <p className="text-ink-2">Nothing found. Treated as driven from outside.</p>}
                  </div>
                  <div>
                    <div className="font-medium mb-1">Affects</div>
                    {inspect.effects.length ? <EdgeList edges={inspect.effects} pick={(e) => e.target} stability={dyn?.stability} /> : <p className="text-ink-2">Nothing. Changing it would not change anything else.</p>}
                  </div>
                  {inspect.model && <p className="text-ink-2">Fitted equation: {inspect.model.model}, explains {pct(inspect.model.r2)} of its variation.</p>}
                  {lit.nodes.size > 0 && <p className="text-causal">Has a causal path to a trip limit (highlighted).</p>}
                </div>
              )}
            </Panel>
            <Panel title="Compare with ground truth" tone={truth ? "truth" : "plain"}>
              <Toggle checked={truth} onChange={setTruth} label="Show the simulator's true graph"
                hint="Amber dotted: link the engine found that isn't real. Red dotted: real link it missed." />
              {truth && m && (
                <div className="mt-3 grid gap-1 text-[13.5px]">
                  <TruthTag />
                  <p>Correct directed links: precision {pct(m.dir_precision)}, recall {pct(m.dir_recall)}.</p>
                  <p>Structural Hamming distance: {num(m.shd, 0)} (0 is perfect).</p>
                </div>
              )}
            </Panel>
            <Legend />
          </div>
        </div>
      )}
      {graph && <div className="mt-4"><DynamicPanel onData={setDyn} /></div>}
      {graph && graph.warnings.length > 0 && (
        <div className="mt-4 grid gap-2">{graph.warnings.map((w, i) => <Note key={i} tone="amber">{w}</Note>)}</div>
      )}
    </Page>
  );
}

function EdgeList({ edges, pick, stability }: { edges: Edge[]; pick: (e: Edge) => string; stability?: Record<string, number> }) {
  return (
    <ul className="grid gap-0.5">
      {edges.sort((a, b) => Math.abs(b.strength) - Math.abs(a.strength)).map((e, i) => (
        <li key={i} className="grid">
          <span>{nice(pick(e))}</span>
          <span className="text-ink-2 tnum text-[12.5px]">
            {e.kind !== "directed" ? "direction unknown" : e.lag === 0 ? "same minute" : `${e.lag} min`}, r={e.strength.toFixed(2)}
            {stability && e.kind === "directed" && stability[`${e.source}->${e.target}`] != null && `, found in ${Math.round(100 * stability[`${e.source}->${e.target}`])}% of time windows`}
          </span>
        </li>
      ))}
    </ul>
  );
}

function Legend() {
  return (
    <Panel title="Reading the map">
      <ul className="grid gap-1.5 text-[13px]">
        <li className="flex items-center gap-2"><span className="w-7 border-t-[3px] border-ink-2" />Causal link; thicker = stronger</li>
        <li className="flex items-center gap-2"><span className="w-7 border-t-2 border-dashed border-ink-2" />Linked, direction can't be told from data</li>
        <li className="flex items-center gap-2"><span className="w-7 border-t-[3px] border-causal" />Path from the selection to a trip limit</li>
        <li className="flex items-center gap-2"><span className="w-4 h-3 bg-surface border border-rule" style={{ boxShadow: "inset 3px 0 0 #1f5fa8" }} />Set-point an operator can change</li>
      </ul>
    </Panel>
  );
}
