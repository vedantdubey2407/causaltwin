// Shared app state: the active dataset, its discovered graph, and the latest recommendation.
import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { api, type Discovered, type Episode, type Generated, type RecResponse, type Spec } from "./api";

export const DEFAULT_EPISODE: Episode = { load: 92, ambient_temp: 38, horizon: 120 };

type Phase = "idle" | "generating" | "discovering" | "ready" | "error";
type Ctx = {
  phase: Phase;
  error: string | null;
  spec: Spec | null;
  scenarios: string[];
  data: Generated | null;
  discovered: Discovered | null;
  episode: Episode;
  setEpisode: (e: Episode) => void;
  rec: RecResponse | null;
  recTarget: number;
  setRec: (r: RecResponse | null, target?: number) => void;
  load: (scenario: string, seed: number) => Promise<void>;
  relearn: (adaptive: boolean) => Promise<void>;
  adapted: boolean;
};

const AppCtx = createContext<Ctx | null>(null);

export function AppProvider({ children }: { children: ReactNode }) {
  const [phase, setPhase] = useState<Phase>("idle");
  const [error, setError] = useState<string | null>(null);
  const [spec, setSpec] = useState<Spec | null>(null);
  const [scenarios, setScenarios] = useState<string[]>([]);
  const [data, setData] = useState<Generated | null>(null);
  const [discovered, setDiscovered] = useState<Discovered | null>(null);
  const [episode, setEpisode] = useState<Episode>(DEFAULT_EPISODE);
  const [rec, setRecState] = useState<RecResponse | null>(null);
  const [recTarget, setRecTarget] = useState(0.2);
  const [adapted, setAdapted] = useState(false);
  const started = useRef(false);

  const load = useCallback(async (scenario: string, seed: number) => {
    setError(null);
    setRecState(null);
    try {
      setPhase("generating");
      const g = await api.generate(scenario, seed);
      setData(g);
      setPhase("discovering");
      const d = await api.discover(g.dataset_id);
      setDiscovered(d);
      setAdapted(false);
      setPhase("ready");
    } catch (e: any) {
      setError(e.message);
      setPhase("error");
    }
  }, []);

  useEffect(() => {
    if (started.current) return;
    started.current = true;
    api.status()
      .then((s) => {
        setSpec(s.spec);
        setScenarios(s.scenarios);
        return load("clean", 0);
      })
      .catch((e) => { setError(e.message); setPhase("error"); });
  }, [load]);

  const relearn = useCallback(async (adaptive: boolean) => {
    if (!data) return;
    setError(null);
    setRecState(null);
    try {
      setPhase("discovering");
      const d = await api.discover(data.dataset_id, adaptive);
      setDiscovered(d);
      setAdapted(d.adapted);
      setPhase("ready");
    } catch (e: any) { setError(e.message); setPhase("error"); }
  }, [data]);

  const setRec = (r: RecResponse | null, target?: number) => {
    setRecState(r);
    if (target !== undefined) setRecTarget(target);
  };

  return (
    <AppCtx.Provider value={{ phase, error, spec, scenarios, data, discovered, episode, setEpisode, rec, recTarget, setRec, load, relearn, adapted }}>
      {children}
    </AppCtx.Provider>
  );
}

export function useApp() {
  const c = useContext(AppCtx);
  if (!c) throw new Error("useApp outside provider");
  return c;
}

// ---------- shared formatting ----------
export const pct = (x: number | null | undefined, d = 0) => (x == null ? "–" : `${(100 * x).toFixed(d)}%`);
export const num = (x: number | null | undefined, d = 1) => (x == null ? "–" : x.toFixed(d));
export const NICE: Record<string, string> = {
  ambient_temp: "Ambient temperature", humidity: "Humidity", load: "Production load", motor_current: "Motor current",
  pump_speed: "Coolant pump speed", lube_rate: "Lubrication rate", coolant_flow: "Coolant flow",
  coolant_pressure: "Coolant pressure", temperature: "Machine temperature", fan_speed: "Fan speed",
  vibration: "Vibration", degradation: "Bearing degradation", acoustic_emission: "Acoustic emission",
  oil_temp: "Oil temperature", coolant_outlet_temp: "Coolant outlet temperature",
};
export const nice = (v: string) => NICE[v] ?? v;
export const SCENARIO_NAMES: Record<string, string> = {
  clean: "Clean", high_noise: "High noise", hidden_confounder: "Hidden confounder", regime_shift: "Regime shift",
  unseen_params: "Unseen parameters", missing_data: "Missing data", strong_nonlinearity: "Strong nonlinearity",
};
/** "pump_speed +20" or "pump_speed shift +20" -> "Coolant pump speed +20"; "x set 40" -> "X held at 40" */
export function niceAction(label: string) {
  return label.split(" + ").map((p) => {
    const [v, ...rest] = p.split(" ");
    let tail = rest.join(" ");
    if (rest[0] === "shift") tail = rest.slice(1).join(" ");
    else if (rest[0] === "set") tail = `held at ${rest.slice(1).join(" ").replace(/^\+/, "")}`;
    else if (rest[0] === "scale") tail = `scaled by ${rest.slice(1).join(" ")}`;
    return NICE[v] ? `${NICE[v]} ${tail}` : p;
  }).join(" and ");
}

/** Replace snake_case variable names inside engine-generated text with readable names. */
export function niceText(s: string) {
  return s.replace(/\b([a-z]+(?:_[a-z]+)+|load|temperature|vibration|degradation|humidity)\b/g, (m) => NICE[m] ?? m)
    .replace(/ -> /g, " → ");
}
