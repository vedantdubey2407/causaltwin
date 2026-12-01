import type { ReactNode } from "react";
import { pct } from "../state";

export function Page({ title, intro, children, actions }: { title: string; intro?: ReactNode; children: ReactNode; actions?: ReactNode }) {
  return (
    <div className="max-w-[1180px] px-8 py-7">
      <div className="flex items-end justify-between gap-6 mb-5">
        <div>
          <h1 className="text-[26px] font-semibold leading-tight tracking-[-0.01em]">{title}</h1>
          {intro && <p className="text-ink-2 mt-1 max-w-[68ch]">{intro}</p>}
        </div>
        {actions}
      </div>
      {children}
    </div>
  );
}

export function Panel({ title, note, children, className = "", tone = "plain" }: {
  title?: ReactNode; note?: ReactNode; children: ReactNode; className?: string; tone?: "plain" | "truth" }) {
  const truth = tone === "truth";
  return (
    <section className={`bg-surface border ${truth ? "border-dashed border-[#7a6a9e]" : "border-rule-soft"} ${className}`}>
      {(title || note) && (
        <header className={`flex items-baseline justify-between gap-4 px-4 pt-3 pb-2 border-b ${truth ? "border-dashed border-[#7a6a9e]" : "border-rule-soft"}`}>
          {title && <h2 className="font-semibold text-[15px]">{title}</h2>}
          {note && <div className="text-[13px] text-ink-2">{note}</div>}
        </header>
      )}
      <div className="p-4">{children}</div>
    </section>
  );
}

export function Button({ children, onClick, disabled, kind = "primary", type = "button" }: {
  children: ReactNode; onClick?: () => void; disabled?: boolean; kind?: "primary" | "quiet"; type?: "button" | "submit" }) {
  const base = "h-9 px-4 text-[14px] font-medium border disabled:opacity-50 disabled:cursor-not-allowed";
  const style = kind === "primary"
    ? "bg-causal text-white border-causal hover:bg-[#184d8a]"
    : "bg-surface text-ink border-rule hover:border-ink-2";
  return <button type={type} className={`${base} ${style}`} onClick={onClick} disabled={disabled}>{children}</button>;
}

export function Toggle({ checked, onChange, label, hint }: { checked: boolean; onChange: (v: boolean) => void; label: string; hint?: string }) {
  return (
    <label className="flex items-start gap-2 cursor-pointer select-none">
      <input type="checkbox" className="mt-[3px] accent-[#1f5fa8]" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span>
        <span className="text-[14px]">{label}</span>
        {hint && <span className="block text-[12.5px] text-ink-2">{hint}</span>}
      </span>
    </label>
  );
}

export function Working({ text }: { text: string }) {
  return (
    <div className="flex items-center gap-3 text-ink-2 text-[14px]" role="status">
      <span className="inline-block w-3 h-3 border-2 border-causal border-t-transparent rounded-full animate-spin" />
      {text}
    </div>
  );
}

export function ErrorNote({ children }: { children: ReactNode }) {
  return <div className="border-l-4 border-trip bg-trip-soft px-3 py-2 text-[14px]" role="alert">{children}</div>;
}

export function Note({ children, tone = "plain" }: { children: ReactNode; tone?: "plain" | "amber" | "truth" }) {
  const c = tone === "amber" ? "border-amber bg-amber-soft" : tone === "truth" ? "border-[#7a6a9e] bg-[#ece8f3]" : "border-rule bg-panel/60";
  return <div className={`border-l-4 ${c} px-3 py-2 text-[13.5px]`}>{children}</div>;
}

/** Tag that marks ground-truth content: shown only for evaluation, never used by the engine. */
export function TruthTag() {
  return <span className="inline-block text-[12px] px-1.5 border border-[#7a6a9e] text-[#5b4b80] bg-[#ece8f3]">Ground truth (simulator)</span>;
}

/** Analog-style risk scale: target marker, no-action reading (grey), with-action reading (causal blue) + band. */
export function RiskScale({ before, after, band, target, beforeLabel = "No action", afterLabel = "With action" }: {
  before: number; after?: number | null; band?: [number, number] | null; target?: number; beforeLabel?: string; afterLabel?: string }) {
  const x = (p: number) => `${Math.max(0, Math.min(1, p)) * 100}%`;
  return (
    <div className="pt-6 pb-7">
      <div className="relative h-3 bg-panel border border-rule">
        {target != null && <div className="absolute top-0 bottom-0 left-0 bg-[#e9edf0]" style={{ width: x(target) }} />}
        {band && <div className="absolute -top-px -bottom-px bg-causal-soft border-x border-causal" style={{ left: x(band[0]), width: `calc(${x(band[1])} - ${x(band[0])})` }} />}
        {target != null && (
          <div className="absolute -top-2 -bottom-2 border-l-2 border-dashed border-ink" style={{ left: x(target) }}>
            <span className="absolute top-[22px] left-1 text-[12px] text-ink whitespace-nowrap">target {pct(target)}</span>
          </div>
        )}
        <Marker at={x(before)} color="var(--color-ref)" label={`${beforeLabel} ${pct(before)}`} below />
        {after != null && <Marker at={x(after)} color="var(--color-causal)" label={`${afterLabel} ${pct(after)}`} />}
      </div>
      <div className="flex justify-between text-[11.5px] text-ink-2 mt-1 tnum">
        {[0, 0.5, 1].map((t) => {
          // Hide an end/middle tick when a label under the bar (no-action reading or target) would overlap it.
          const near = [before, target].some((v) => v != null && Math.abs(v - t) < (t === 0.5 ? 0.07 : 0.12));
          return <span key={t} className={near ? "invisible" : ""}>{t * 100}%</span>;
        })}
      </div>
    </div>
  );
}

function Marker({ at, color, label, below }: { at: string; color: string; label: string; below?: boolean }) {
  return (
    <div className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2" style={{ left: at }}>
      <div className="w-3.5 h-5 border-2 border-surface" style={{ background: color }} />
      <span className={`absolute ${below ? "top-6" : "-top-[26px]"} left-1/2 -translate-x-1/2 whitespace-nowrap text-[12.5px] font-medium`} style={{ color: below ? "var(--color-ink-2)" : color }}>{label}</span>
    </div>
  );
}

export function Stat({ value, label, tone = "plain" }: { value: ReactNode; label: ReactNode; tone?: "plain" | "trip" | "causal" }) {
  const c = tone === "trip" ? "text-trip" : tone === "causal" ? "text-causal" : "text-ink";
  return (
    <div>
      <div className={`figure text-[30px] font-semibold leading-none ${c}`}>{value}</div>
      <div className="text-[13px] text-ink-2 mt-1">{label}</div>
    </div>
  );
}
