import { useState } from "react";
import { api, type ActionResult } from "../api";
import { Button, ErrorNote, Note, Page, Panel, RiskScale, Toggle, TruthTag, Working } from "../components/ui";
import { DEFAULT_EPISODE, nice, niceAction, niceText, num, pct, useApp } from "../state";

export function Recommend() {
  const { data, spec, phase, rec, setRec, recTarget, episode, setEpisode } = useApp();
  const [target, setTarget] = useState(recTarget);
  const [maxActions, setMaxActions] = useState(2);
  const [knobs, setKnobs] = useState<string[]>([]);
  const [history, setHistory] = useState(true);
  const [verify, setVerify] = useState(false);
  const [ep, setEp] = useState(episode);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const allKnobs = spec?.actionable.map((a) => a.name).filter((k) => data?.observed_variables.includes(k)) ?? [];
  const run = async () => {
    if (!data) return;
    setBusy(true); setErr(null);
    try {
      setEpisode(ep);
      const r = await api.recommend(data.dataset_id, { target, max_actions: maxActions, knobs: knobs.length ? knobs : null,
        history_check: history, verify, episode: ep });
      setRec(r, target);
    } catch (e: any) { setErr(e.message); } finally { setBusy(false); }
  };
  const r = rec?.recommendation;
  const truth = new Map((rec?.ground_truth_check?.results ?? []).map((x) => [x.action, x.p]));
  const unit = (v: string) => spec?.variables.find((x) => x.name === v)?.unit ?? "";

  return (
    <Page title="Recommend the cheapest safe action"
      intro="Searches single and paired set-point changes, estimates each one's failure risk with the causal model, and returns the cheapest one whose upper estimate stays within your target.">
      <Panel>
        <div className="grid grid-cols-[1fr_1fr_1.2fr] max-lg:grid-cols-1 gap-6">
          <div className="grid gap-3 content-start">
            <label className="grid gap-1 text-[14px]">
              <span className="flex justify-between"><span>Maximum acceptable failure risk</span><span className="figure text-[18px]">{pct(target)}</span></span>
              <input type="range" min={0.05} max={0.4} step={0.01} value={target} onChange={(e) => setTarget(Number(e.target.value))} />
            </label>
            <label className="grid gap-1 text-[14px]">At most this many set-points at once
              <select value={maxActions} onChange={(e) => setMaxActions(Number(e.target.value))} className="h-9 px-2 bg-surface border border-rule w-24">
                {[1, 2, 3].map((n) => <option key={n} value={n}>{n}</option>)}
              </select>
            </label>
          </div>
          <fieldset className="grid gap-1.5 content-start text-[14px]">
            <legend className="mb-1">Set-points allowed (none ticked = all)</legend>
            {allKnobs.map((k) => {
              const a = spec?.actionable.find((x) => x.name === k);
              return <Toggle key={k} checked={knobs.includes(k)} onChange={(on) => setKnobs(on ? [...knobs, k] : knobs.filter((x) => x !== k))}
                label={nice(k)} hint={a ? `${a.lower}–${a.upper} ${unit(k)}, cost ${a.cost_per_unit} per unit changed` : undefined} />;
            })}
          </fieldset>
          <div className="grid gap-3 content-start text-[14px]">
            <div className="grid grid-cols-3 gap-2">
              <label className="grid gap-1 text-[13px] text-ink-2">Load %<input type="number" value={ep.load} min={10} max={100} onChange={(e) => setEp({ ...ep, load: Number(e.target.value) })} className="h-9 px-2 bg-surface border border-rule text-ink tnum" /></label>
              <label className="grid gap-1 text-[13px] text-ink-2">Ambient °C<input type="number" value={ep.ambient_temp} min={-10} max={55} onChange={(e) => setEp({ ...ep, ambient_temp: Number(e.target.value) })} className="h-9 px-2 bg-surface border border-rule text-ink tnum" /></label>
              <label className="grid gap-1 text-[13px] text-ink-2">Minutes<input type="number" value={ep.horizon} min={30} max={480} onChange={(e) => setEp({ ...ep, horizon: Number(e.target.value) })} className="h-9 px-2 bg-surface border border-rule text-ink tnum" /></label>
            </div>
            <Toggle checked={history} onChange={setHistory} label="Cross-check with history" hint="If failures followed similar conditions more often than the model predicts, calibrate it upward" />
            <Toggle checked={verify} onChange={setVerify} label="Also check the result in the real simulator" hint="Ground truth, shown for evaluation only" />
            <div className="flex gap-3">
              <Button onClick={run} disabled={busy || phase !== "ready"}>Find the cheapest safe action</Button>
              <Button kind="quiet" onClick={() => setEp(DEFAULT_EPISODE)}>Reset episode</Button>
            </div>
          </div>
        </div>
      </Panel>

      <div className="mt-4 grid gap-4">
        {busy && <Working text="Screening about 900 candidates, then re-checking the cheapest promising ones on 10 refitted models (15–30 s)…" />}
        {err && <ErrorNote>{err}</ErrorNote>}
        {r && !busy && (
          <>
            <Panel title={r.feasible ? `Recommended: ${niceAction(r.best!.label)}` : "No searched action meets the target"}
              note={`${r.n_candidates} candidates screened, ${r.n_checked} re-checked`}>
              <RiskScale before={r.before.p_median} after={(r.best ?? r.alternatives[0])?.p_median}
                band={r.best ? [r.best.p_median, r.best.p_upper] : null} target={r.target} afterLabel={r.best ? "With action" : "Closest"} />
              <ul className="grid gap-2 text-[14.5px]">{r.explanation.map((e, i) => <li key={i} className="max-w-[90ch]">{niceText(e)}</li>)}</ul>
            </Panel>
            <Panel title="Options compared" note="Upper = 90th percentile over refitted models; the rule uses it">
              <table className="w-full text-[14px]">
                <thead><tr className="text-left text-ink-2 border-b border-rule">
                  <th className="py-1.5 font-medium">Action</th><th className="font-medium text-right">Cost</th>
                  <th className="font-medium text-right">Estimated risk</th><th className="font-medium text-right">Upper</th>
                  <th className="font-medium text-right">Meets target</th>{truth.size > 0 && <th className="font-medium text-right">True risk <TruthTag /></th>}
                </tr></thead>
                <tbody>
                  {[{ ...r.before, label: "no action" } as ActionResult, ...(r.best ? [r.best] : []), ...r.alternatives].map((a, i) => (
                    <tr key={i} className={`border-b border-rule-soft ${i === 1 && r.best ? "bg-causal-soft/60" : ""}`}>
                      <td className="py-1.5">{a.label === "no action" ? "No action" : niceAction(a.label)}{i === 1 && r.best ? " (recommended)" : ""}</td>
                      <td className="text-right tnum">{num(a.cost, 1)}</td>
                      <td className="text-right tnum">{pct(a.p_median)}</td>
                      <td className="text-right tnum">{pct(a.p_upper)}</td>
                      <td className="text-right">{a.passes ? "yes" : "no"}</td>
                      {truth.size > 0 && <td className="text-right tnum">{pct(truth.get(a.label))}</td>}
                    </tr>
                  ))}
                </tbody>
              </table>
            </Panel>
            <div className="grid grid-cols-2 max-lg:grid-cols-1 gap-4">
              <Panel title="Remaining risk by trip limit" note="With the recommended action">
                <ul className="grid gap-2 text-[14px]">
                  {Object.entries(r.risk_by_trip).map(([k, v]) => (
                    <li key={k} className="grid grid-cols-[1fr_120px_48px] items-center gap-3">
                      <span>{nice(k.split(" ")[0])} {k.split(" ").slice(1).join(" ")}</span>
                      <span className="h-2 bg-panel border border-rule-soft relative"><span className="absolute inset-y-0 left-0 bg-trip" style={{ width: `${Math.min(v, 1) * 100}%` }} /></span>
                      <span className="text-right tnum">{pct(v)}</span>
                    </li>
                  ))}
                </ul>
              </Panel>
              <Panel title="What this relies on">
                <ul className="grid gap-1.5 text-[13.5px] list-disc pl-4">{r.assumptions.map((a, i) => <li key={i}>{niceText(a)}</li>)}</ul>
              </Panel>
            </div>
            {r.warnings.map((w, i) => <Note key={i} tone="amber">{niceText(w)}</Note>)}
          </>
        )}
      </div>
    </Page>
  );
}
