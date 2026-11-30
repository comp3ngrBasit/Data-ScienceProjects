import { useMemo, useState } from "react";
import { useApi, usd, pct } from "../api";
import type { Any } from "../api";
import { Bar, Card, ErrorBox, Loading, Provenance, RiskBadge } from "../components/ui";
import { Plot } from "../components/Plot";
import { SERIES, STATUS } from "../theme";

const COLS: [string, string][] = [["vulnerability_score", "Vulnerability"], ["expected_loss", "Exp. loss 90d"], ["p90", "P(disruption)"],
  ["p_effective_outage", "P(eff. outage)"], ["country_risk", "Country risk"], ["annual_spend_usd", "Annual spend"]];

export default function Suppliers() {
  const { data, error, loading, reload } = useApi("/api/suppliers?limit=500");
  const [sort, setSort] = useState("vulnerability_score");
  const [tier, setTier] = useState<number | null>(null);
  const [single, setSingle] = useState(false);
  const [sel, setSel] = useState<string | null>(null);
  const rows = useMemo(() => (data ?? []).filter((s: Any) => (tier === null || s.tier === tier) && (!single || s.single_source))
    .sort((a: Any, b: Any) => (b[sort] ?? -1) - (a[sort] ?? -1)), [data, sort, tier, single]);
  const detail = useApi(sel ? `/api/suppliers/${sel}` : null, [sel]);
  if (error) return <ErrorBox error={error} onRetry={reload} />;
  if (loading || !data) return <Loading />;
  const s = rows.find((r: Any) => r.id === sel) ?? rows[0];
  const maxV = Math.max(...rows.map((r: Any) => r.vulnerability_score || 0), 1);
  return (
    <>
      <div className="top"><div><h1>Supplier Vulnerability Rankings</h1>
        <p>Vulnerability blends each supplier's probability of causing an effective outage (own failure or starved by tier-2) with the
          financial loss Monte Carlo attributes to it. Supplier entities are synthetic; their country risk is real.</p></div>
        <div className="top-r"><Provenance kind="synthetic" /></div></div>
      <div className="filters">
        <span className="tiny">Tier</span>
        {[null, 1, 2].map((t) => <button key={String(t)} className={`chip ${tier === t ? "on" : ""}`} onClick={() => setTier(t)}>{t === null ? "All" : `Tier ${t}`}</button>)}
        <button className={`chip ${single ? "on" : ""}`} onClick={() => setSingle(!single)}>Single-sourced only</button>
        <span className="tiny">{rows.length} suppliers · sorted by {COLS.find((c) => c[0] === sort)?.[1]}</span>
      </div>
      <div className="grid g-2-1">
        <Card>
          <div className="scroll" style={{ maxHeight: 640 }}><table className="t">
            <thead><tr><th>#</th><th>Supplier</th>{COLS.map(([k, l]) => <th key={k} className="s n" onClick={() => setSort(k)}>{l}{sort === k ? " ▾" : ""}</th>)}</tr></thead>
            <tbody>{rows.map((r: Any, i: number) => (
              <tr key={r.id} className={r.id === s?.id ? "sel" : ""} onClick={() => setSel(r.id)} style={{ cursor: "pointer" }}>
                <td className="muted">{i + 1}</td>
                <td><b>{r.name}</b> <span className="tiny">{r.id}</span><div className="tiny">T{r.tier} · {r.commodity} · {r.city}, {r.iso3}{r.single_source ? " · ⚠ single-source" : ""}</div></td>
                <td className="n"><div className="row" style={{ justifyContent: "flex-end" }}><Bar value={r.vulnerability_score} max={maxV} color={SERIES[1]} />{r.vulnerability_score?.toFixed(0)}</div></td>
                <td className="n">{usd(r.expected_loss)}</td><td className="n">{pct(r.p90)}</td><td className="n">{pct(r.p_effective_outage)}</td>
                <td className="n">{r.country_risk?.toFixed(0) ?? "–"}</td><td className="n">{usd(r.annual_spend_usd)}</td></tr>))}
            </tbody></table></div>
        </Card>
        {s && (
          <Card title={s.name} subtitle={`${s.id} · Tier ${s.tier} · ${s.city}, ${s.iso3}`} right={<RiskBadge score={s.country_risk} />}>
            <dl className="kv">
              <dt>Commodity</dt><dd>{s.commodity}</dd><dt>Sourcing</dt><dd>{s.single_source ? <span style={{ color: STATUS.serious }}>◆ single-sourced</span> : "multi-sourced"}</dd>
              <dt>P(disruption, 90d)</dt><dd>{pct(s.p90)}</dd><dt>P(effective outage)</dt><dd>{pct(s.p_effective_outage)} <span className="tiny">incl. upstream starvation</span></dd>
              <dt>Expected loss</dt><dd>{usd(s.expected_loss)}</dd><dt>Lead time</dt><dd>{s.lead_time_days?.toFixed(0)} days (CV {s.lead_time_cv?.toFixed(2)})</dd>
              <dt>Quality / financial</dt><dd>{s.quality_score?.toFixed(2)} / {s.financial_health?.toFixed(2)}</dd>
            </dl>
            <h4 style={{ margin: "16px 0 4px", fontSize: 12.5 }}>Hazard drivers (log-odds contributions)</h4>
            <Plot height={170} data={[{ type: "bar", orientation: "h", y: ["Country risk (real)", "Financial health", "Quality", "Live signals"],
              x: [s.driver_country, s.driver_financial, s.driver_quality, s.driver_live_signals], marker: { color: SERIES[0] },
              hovertemplate: "%{y}: +%{x:.2f} log-odds<extra></extra>" }]} layout={{ margin: { l: 130, r: 10, t: 4, b: 28 } }} />
            {detail.data && (<>
              <h4 style={{ margin: "12px 0 4px", fontSize: 12.5 }}>Network links</h4>
              <div className="small">
                {detail.data.upstream.map((e: Any) => <div key={e.src_id}>↑ {e.src_id} supplies {e.component} ({pct(e.share, 0)} share) · {e.mode} {e.transit_days}d</div>)}
                {detail.data.downstream.map((e: Any) => <div key={e.dst_id}>↓ feeds {e.dst_id} with {e.component} ({pct(e.share, 0)} share) · {e.mode} {e.transit_days}d{e.chokepoints?.length ? ` via ${e.chokepoints.join(", ")}` : ""}</div>)}
              </div></>)}
            <p className="tiny" style={{ marginTop: 12 }}>Probabilities come from a documented prior hazard model (no public supplier-failure labels exist); country risk inputs are real World Bank data.</p>
          </Card>)}
      </div>
    </>
  );
}
