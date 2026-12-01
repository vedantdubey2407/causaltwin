import { useState, type ReactNode } from "react";
import { SCENARIO_NAMES, useApp } from "../state";

export const ROUTES = [
  { id: "overview", label: "Overview", hint: "Risk and the recommended action" },
  { id: "sensors", label: "Sensors", hint: "Simulated sensor history" },
  { id: "graph", label: "Causal map", hint: "What causes what" },
  { id: "whatif", label: "What-if", hint: "Try an intervention" },
  { id: "recommend", label: "Recommend", hint: "Cheapest action that meets a target" },
  { id: "seeing", label: "Seeing vs doing", hint: "Correlation-based tools vs CausalTwin" },
  { id: "evaluation", label: "Evaluation", hint: "Held-out results" },
  { id: "realdata", label: "Real data", hint: "NASA turbofan engines" },
  { id: "assumptions", label: "Assumptions", hint: "What the method relies on" },
] as const;
export type Route = (typeof ROUTES)[number]["id"];

export function Shell({ route, go, children }: { route: Route; go: (r: Route) => void; children: ReactNode }) {
  return (
    <div className="h-full grid grid-cols-[232px_1fr] grid-rows-[auto_1fr] max-md:grid-cols-1">
      <StatusStrip real={route === "realdata"} />
      <nav className="row-start-2 bg-[#d5dade] border-r border-rule overflow-y-auto max-md:hidden" aria-label="Sections">
        <ul className="py-3">
          {ROUTES.map((r) => (
            <li key={r.id}>
              <button
                onClick={() => go(r.id)}
                aria-current={route === r.id ? "page" : undefined}
                className={`w-full text-left px-5 py-2.5 border-l-4 ${route === r.id ? "border-causal bg-surface" : "border-transparent hover:bg-[#e3e6e9]"}`}
              >
                <span className={`block text-[15px] ${route === r.id ? "font-semibold" : ""}`}>{r.label}</span>
                <span className="block text-[12.5px] text-ink-2">{r.hint}</span>
              </button>
            </li>
          ))}
        </ul>
      </nav>
      <main className="row-start-2 overflow-y-auto" id="main">{children}</main>
    </div>
  );
}

function StatusStrip({ real = false }: { real?: boolean }) {
  const { phase, data, scenarios, load, error } = useApp();
  const [scenario, setScenario] = useState("clean");
  const [seed, setSeed] = useState(0);
  const busy = phase === "generating" || phase === "discovering";
  const state =
    phase === "generating" ? "Simulating plant history…" :
    phase === "discovering" ? "Discovering causal structure…" :
    phase === "ready" && data ? `${SCENARIO_NAMES[data.scenario] ?? data.scenario}, seed ${data.seed}, ${data.n_steps.toLocaleString()} minutes of history` :
    phase === "error" ? (error ?? "Error") : "Starting…";
  return (
    <header className="col-span-2 max-md:col-span-1 bg-ink text-[#e9edf0] flex flex-wrap items-center gap-x-6 gap-y-2 px-5 py-2.5">
      <div className="flex items-baseline gap-3">
        <span className="font-semibold text-[17px] tracking-[0.01em]">CausalTwin</span>
        <span className="text-[13px] text-[#aab3bb]">{real ? "NASA C-MAPSS FD001" : "Cooling unit 1"}</span>
      </div>
      {real ? (
        <span className="text-[12px] px-1.5 py-px border border-[#aab3bb] text-[#cfd6dc]" title="External data set with no known causal graph">External data, no ground truth</span>
      ) : (<>
      <span className="text-[12px] px-1.5 py-px border border-amber text-amber" title="All data comes from a simulator with a known causal structure">Simulated data</span>
      <span className={`text-[13.5px] ${phase === "error" ? "text-[#ff9aa6]" : "text-[#cfd6dc]"}`} role="status">{state}</span>
      </>)}
      <form className="ml-auto flex items-center gap-2 text-[13.5px]" onSubmit={(e) => { e.preventDefault(); load(scenario, seed); }}>
        <label className="sr-only" htmlFor="scen">Scenario</label>
        <select id="scen" value={scenario} onChange={(e) => setScenario(e.target.value)}
          className="bg-[#2a333b] border border-[#46515b] h-8 px-2 text-[#e9edf0]">
          {(scenarios.length ? scenarios : ["clean"]).map((s) => <option key={s} value={s}>{SCENARIO_NAMES[s] ?? s}</option>)}
        </select>
        <label className="text-[#aab3bb]" htmlFor="seed">Seed</label>
        <input id="seed" type="number" min={0} value={seed} onChange={(e) => setSeed(Math.max(0, Number(e.target.value)))}
          className="w-20 bg-[#2a333b] border border-[#46515b] h-8 px-2 tnum" />
        <button type="submit" disabled={busy} className="h-8 px-3 border border-[#7d8a96] hover:bg-[#2a333b] disabled:opacity-50">
          {busy ? "Working…" : "Simulate new history"}
        </button>
      </form>
    </header>
  );
}
