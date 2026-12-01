// Thin typed client for the CausalTwin API. Every number on screen comes from these calls.
const BASE = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "") ?? "";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(BASE + path, { headers: { "content-type": "application/json" }, ...init });
  } catch {
    throw new ApiError(0, "Can't reach the CausalTwin API. Check that the backend is running.");
  }
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = body?.detail;
    const msg = typeof d === "string" ? d : Array.isArray(d) ? d.map((x: any) => x.msg).join("; ") : res.statusText;
    throw new ApiError(res.status, msg);
  }
  return body as T;
}
const post = <T,>(path: string, body: unknown) => call<T>(path, { method: "POST", body: JSON.stringify(body) });

// ---------- types (subset of what the API returns) ----------
export type Estimate = { p: number; ci_low: number; ci_high: number; n: number };
export type SpecVar = { name: string; unit: string; kind: string; description: string; observed: boolean;
  actionable: boolean; trip_limit: number | null };
export type Spec = { variables: SpecVar[]; actionable: { name: string; lower: number; upper: number;
  cost_per_unit: number; step: number }[]; trip_rules: { variable: string; limit: number; direction: string }[] };
export type Status = { scenarios: string[]; spec: Spec; current: string | null;
  datasets: { dataset_id: string; scenario: string; seed: number; n_steps: number; has_graph: boolean }[] };
export type Generated = { dataset_id: string; scenario: string; seed: number; n_steps: number; observed_variables: string[];
  missing_fraction: number; scenario_info: Record<string, any> };
export type Edge = { source: string; target: string; lag: number; kind: "directed" | "undirected" | "conflicting";
  strength: number; p_value: number };
export type Graph = { method: string; tau_max: number; alpha: number; warnings: string[];
  nodes: { id: string; kind: string; actionable: boolean; trip_variable: boolean }[]; edges: Edge[] };
export type ModelNode = { variable: string; parents: string[]; model: string; r2: number; n_obs: number };
export type Discovered = { dataset_id: string; graph: Graph; model: ModelNode[]; model_warnings: string[]; seconds: number };
export type GraphWithTruth = { graph: Graph; ground_truth?: { label: string; edges: { source: string; target: string; lag: number }[];
  metrics: Record<string, number> } };
export type Band = { mean: number[]; p10: number[]; p90: number[] };
export type SimResult = {
  actions: string;
  estimate: { no_action: Estimate; with_action: Estimate; risk_change: number };
  calibrated?: { history: any; calibration: [number, number]; note: string;
    no_action: { median: number; p10: number; p90: number }; with_action: { median: number; p10: number; p90: number } };
  trajectories: { t: number[]; variables: Record<string, { no_action: Band; with_action: Band }>; trip_limits: Record<string, number> };
  paths: Record<string, string[]>;
  ground_truth_check?: { label: string; no_action: Estimate; with_action: Estimate; risk_change: number };
  seconds: number;
};
export type ActionResult = { actions: { variable: string; kind: string; value: number }[]; cost: number; p_point: number;
  p_median: number; p_upper: number; mc_low: number; mc_high: number; passes: boolean; label: string };
export type Recommendation = { feasible: boolean; target: number; before: ActionResult; best: ActionResult | null;
  alternatives: ActionResult[]; explanation: string[]; risk_by_trip: Record<string, number>; n_candidates: number;
  n_checked: number; assumptions: string[]; warnings: string[]; history: any; calibration: [number, number] };
export type RecResponse = { recommendation: Recommendation; seconds: number; regime_change?: Dynamic["change"];
  ground_truth_check?: { label: string; results: (Estimate & { action: string })[] } };
export type Series = { t: number[]; series: Record<string, (number | null)[]>; trip_limits: Record<string, number>;
  latest: Record<string, number | null>; regime: { label: string; fouled: boolean[] } | null; step_minutes: number };
export type Job<T> = { job_id: string; status: "queued" | "running" | "done" | "error"; result: T | null; error: string | null; elapsed: number };
export type CompareRow = { target: number; method: string; action: string; cost: number; feasible_own_rule?: boolean;
  pred_p?: number; true_p: number; true_lo: number; true_hi: number; met_target: boolean; worse_than_no_action: boolean;
  oracle_single_cost: number | null };
export type Episode = { load: number; ambient_temp: number; horizon: number };
export type LinkChange = { source: string; target: string; lag: number; before: number; after: number; z: number; relative_change: number };
export type Dynamic = { adapted_model: boolean;
  change: { detected: boolean; change_at: number | null; note: string; max_z: number; links: LinkChange[] };
  windows: { start: number; end: number; edges: string[] }[]; stability: Record<string, number>;
  timeline: { start: number; end: number; mid: number; n_links: number; coef: Record<string, number | null> }[]; tracked_links: string[] };
export type EffectCheck = { treatment: string; outcome: string; horizon_minutes: number; rows: number; adjusted_for: string[];
  naive_effect: number; adjusted_effect: number; sign_flip: boolean; all_passed: boolean; interpretation: string; caveat: string;
  refutations: { test: string; new_effect: number; relative_change: number; p_value: number | null; passed: boolean; rule: string }[] };

export const api = {
  health: () => call<{ status: string }>("/api/health"),
  status: () => call<Status>("/api/simulator/status"),
  generate: (scenario: string, seed: number, n_steps = 10000) => post<Generated>("/api/simulator/generate", { scenario, seed, n_steps }),
  series: (id: string, every = 5, last = 3000) => call<Series>(`/api/simulator/series?dataset_id=${id}&every=${every}&last=${last}`),
  discover: (id: string, adaptive = false) => post<Discovered & { adapted: boolean; adaptation_note: string | null; rows_used: number }>(
    "/api/causal/discover", { dataset_id: id, adaptive }),
  dynamic: (id: string) => call<Dynamic>(`/api/causal/dynamic?dataset_id=${id}`),
  effectCheck: (id: string, treatment: string, outcome: string, horizon = 10) =>
    post<EffectCheck>("/api/causal/effect-check", { dataset_id: id, treatment, outcome, horizon }),
  graph: (id: string, truth: boolean) => call<GraphWithTruth>(`/api/causal/graph?dataset_id=${id}&include_truth=${truth}`),
  seeing: (id: string) => call<{ rows: { variable: string; p_fail_when_low: number; p_fail_when_high: number;
    difference: number; correlation: number }[] }>(`/api/causal/observational?dataset_id=${id}`),
  simulate: (id: string, actions: { variable: string; kind: string; value: number }[], episode: Episode, verify: boolean) =>
    post<SimResult>("/api/intervention/simulate", { dataset_id: id, actions, episode, verify_in_simulator: verify }),
  recommend: (id: string, opts: { target: number; max_actions: number; knobs: string[] | null; history_check: boolean;
    verify: boolean; episode: Episode }) =>
    post<RecResponse>("/api/intervention/recommend", { dataset_id: id, target: opts.target, max_actions: opts.max_actions,
      knobs: opts.knobs, history_check: opts.history_check, verify_in_simulator: opts.verify, episode: opts.episode }),
  compare: (id: string, target: number, episode: Episode) =>
    post<{ job_id: string }>("/api/scenarios/compare", { dataset_id: id, target, episode }),
  job: <T,>(jid: string) => call<Job<T>>(`/api/jobs/${jid}`),
  results: (config: "final" | "eval") => call<any>(`/api/evaluation/results?config=${config}`),
  realdata: () => call<any>("/api/evaluation/realdata"),
};

export async function pollJob<T>(jid: string, onTick?: (j: Job<T>) => void, everyMs = 1500): Promise<T> {
  for (;;) {
    const j = await api.job<T>(jid);
    onTick?.(j);
    if (j.status === "done") return j.result as T;
    if (j.status === "error") throw new ApiError(500, j.error ?? "Job failed");
    await new Promise((r) => setTimeout(r, everyMs));
  }
}
