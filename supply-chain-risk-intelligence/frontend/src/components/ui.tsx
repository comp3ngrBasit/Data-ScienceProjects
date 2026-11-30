import type { ReactNode } from "react";
import { riskStatus } from "../theme";

export function Card({ title, subtitle, children, right, className = "" }:
  { title?: ReactNode; subtitle?: ReactNode; children: ReactNode; right?: ReactNode; className?: string }) {
  return (
    <section className={`card ${className}`}>
      {(title || right) && (
        <header className="card-h">
          <div><h3>{title}</h3>{subtitle && <p className="sub">{subtitle}</p>}</div>
          {right}
        </header>
      )}
      {children}
    </section>
  );
}

export function Kpi({ label, value, hint, tone }: { label: string; value: ReactNode; hint?: ReactNode; tone?: string }) {
  return (
    <div className="kpi">
      <div className="kpi-l">{label}</div>
      <div className="kpi-v" style={tone ? { color: tone } : undefined}>{value}</div>
      {hint && <div className="kpi-h">{hint}</div>}
    </div>
  );
}

export function Provenance({ kind }: { kind: "real" | "synthetic" | "mixed" | "fixture" | string }) {
  const label = { real: "REAL DATA", synthetic: "SYNTHETIC", mixed: "REAL + SYNTHETIC", fixture: "TEST FIXTURE" }[kind] ?? kind;
  return <span className={`prov prov-${kind}`} title={kind === "synthetic" ? "Simulation entity / data – not a real-world observation" : "Sourced real-world data"}>{label}</span>;
}

export function RiskBadge({ score }: { score: number | null | undefined }) {
  const s = riskStatus(score);
  return <span className="badge" style={{ color: s.color, borderColor: s.color }}>{s.icon} {s.label}{score != null && ` · ${score.toFixed(0)}`}</span>;
}

export function Loading({ what = "Loading" }: { what?: string }) {
  return <div className="state"><span className="spinner" /> {what}…</div>;
}

export function ErrorBox({ error, onRetry }: { error: string; onRetry?: () => void }) {
  return <div className="state err">⚠ {error} {onRetry && <button className="btn ghost" onClick={onRetry}>Retry</button>}</div>;
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="state empty">{children}</div>;
}

export function Bar({ value, max = 1, color }: { value: number; max?: number; color: string }) {
  return <div className="minibar"><div style={{ width: `${Math.min(100, (100 * value) / (max || 1))}%`, background: color }} /></div>;
}
