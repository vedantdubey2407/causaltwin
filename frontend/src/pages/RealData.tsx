import { useEffect, useState } from "react";
import { api } from "../api";
import { ErrorNote, Note, Page, Panel, Working } from "../components/ui";

type Link = { key: string; source: string; target: string; lag: number; kind: string; frequency: number; mean_strength: number; stable: boolean; in_both_halves: boolean };
type Showcase = { dataset: string; citation: string; engines: number; cycles: number; variables: string[]; descriptions: Record<string, string>;
  dropped_constant: string[]; settings: Record<string, any>; mean_abs_corr: { raw: number; detrended: number }; links: Link[];
  split_half: { stable_links_a: number; stable_links_b: number; shared: number; jaccard: number };
  seeing: { sensor: string; corr_with_remaining_life: number }[]; caveats: string[] };

const DEFINITIONAL_PAIRS = [["Nc", "NRc"], ["Nf", "NRf"]];
const definitional = (l: Link) => DEFINITIONAL_PAIRS.some(([a, b]) => (l.source === a && l.target === b) || (l.source === b && l.target === a));

export function RealData() {
  const [d, setD] = useState<Showcase | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { api.realdata().then(setD).catch((e) => setErr(e.message)); }, []);
  const UPPER = /\b(hpc|lpc|hpt|lpt)\b/gi;
  const name = (v: string) => {
    const desc = d?.descriptions[v]?.replace(/ \(.*\)$/, "");
    if (!desc) return v;
    const text = desc.charAt(0).toLowerCase() + desc.slice(1);
    return `${v} (${text.replace(UPPER, (m) => m.toUpperCase())})`;
  };

  return (
    <Page title="Real data: NASA turbofan engines"
      intro="The same discovery engine applied to an independent data set: 100 jet engines run until failure (NASA C-MAPSS FD001). There is no known causal graph for this data, so this page reports what was found and how stable it is, not whether it is right.">
      {err && <ErrorNote>{err}</ErrorNote>}
      {!d && !err && <Working text="Loading the precomputed analysis…" />}
      {d && (
        <div className="grid gap-4">
          <div className="grid grid-cols-[1.2fr_1fr] max-lg:grid-cols-1 gap-4 items-start">
            <Panel title="The hidden common cause" note={`${d.engines} engines, ${d.cycles.toLocaleString()} flight cycles`}>
              <p className="text-[14.5px] max-w-[70ch]">Every engine wears out along its own curve, and that hidden wear moves all sensors together.
                Raw sensors are strongly inter-correlated (mean |r| = {d.mean_abs_corr.raw.toFixed(2)}). After removing each engine's smooth wear trend,
                little is left (mean |r| = {d.mean_abs_corr.detrended.toFixed(2)}). Discovery runs on what remains.</p>
              <table className="w-full text-[13.5px] mt-3">
                <thead><tr className="text-left text-ink-2 border-b border-rule"><th className="py-1 font-medium">Sensor</th><th className="font-medium text-right">Correlation with remaining life</th></tr></thead>
                <tbody>{d.seeing.slice(0, 7).map((s) => (
                  <tr key={s.sensor} className="border-b border-rule-soft"><td className="py-1">{name(s.sensor)}</td>
                    <td className="text-right tnum">{s.corr_with_remaining_life.toFixed(2)}</td></tr>
                ))}</tbody>
              </table>
              <p className="text-[12.5px] text-ink-2 mt-2">These sensors predict failure well because they all follow the same wear. That makes them good warning signs, not levers: seeing, not doing.</p>
            </Panel>
            <Panel title="How reproducible are the links?">
              <p className="text-[14px]">Discovery was run on {d.settings.subsamples} random groups of {d.settings.engines_per_subsample} engines. A link is called stable if it appeared in at least {Math.round(100 * d.settings.stable_at)}% of them.</p>
              <p className="text-[14px] mt-2">Engines 1–50 alone gave {d.split_half.stable_links_a} stable links; engines 51–100 gave {d.split_half.stable_links_b}; {d.split_half.shared} appear in both (agreement {Math.round(100 * d.split_half.jaccard)}%).</p>
              <div className="mt-3"><Note>No operator set-points exist in this data, so CausalTwin does not recommend interventions here.</Note></div>
            </Panel>
          </div>
          <Panel title="Links found after removing the wear trend" note="Share of engine subsamples in which each link appeared">
            <table className="w-full text-[13.5px]">
              <thead><tr className="text-left text-ink-2 border-b border-rule"><th className="py-1 font-medium">Link</th><th className="font-medium">Timing</th>
                <th className="font-medium w-[22%]">Found in</th><th className="font-medium text-right whitespace-nowrap px-3">Partial r</th><th className="font-medium w-[17%]">Note</th></tr></thead>
              <tbody>{d.links.filter((l) => l.frequency >= 0.3).slice(0, 18).map((l) => (
                <tr key={l.key} className="border-b border-rule-soft">
                  <td className="py-1.5">{name(l.source)} {l.kind === "directed" ? "→" : "—"} {name(l.target)}</td>
                  <td className="text-ink-2">{l.kind !== "directed" ? "same cycle, undirected" : l.lag === 0 ? "same cycle" : `${l.lag} cycle later`}</td>
                  <td><div className="flex items-center gap-2"><div className="relative h-2 flex-1 bg-panel border border-rule-soft">
                    <div className={`absolute inset-y-0 left-0 ${l.stable ? "bg-causal" : "bg-ref"}`} style={{ width: `${100 * l.frequency}%` }} /></div>
                    <span className="tnum w-10 text-right">{Math.round(100 * l.frequency)}%</span></div></td>
                  <td className="text-right tnum px-3">{l.mean_strength.toFixed(2)}</td>
                  <td className="text-ink-2 text-[12.5px]">{definitional(l) ? "by definition (sanity check)" : l.in_both_halves ? "stable in both halves" : ""}</td>
                </tr>
              ))}</tbody>
            </table>
          </Panel>
          <Panel title="What this does and does not show">
            <ul className="grid gap-1.5 text-[14px] list-disc pl-5">{d.caveats.map((c, i) => <li key={i}>{c}</li>)}</ul>
            <p className="text-[12.5px] text-ink-2 mt-3">Data: {d.citation} Constant channels dropped: {d.dropped_constant.join(", ")}.
              Settings: {d.settings.method}, lag up to {d.settings.tau_max_cycles} cycle, α = {d.settings.alpha}, conditioning sets of at most {d.settings.max_conds_dim}.</p>
          </Panel>
        </div>
      )}
    </Page>
  );
}
