import { useApi, usd, pct } from "../api";
import type { Any } from "../api";
import { Card, ErrorBox, Kpi, Loading, Provenance, RiskBadge, Bar } from "../components/ui";
import GlobeMap from "../components/GlobeMap";
import { Plot } from "../components/Plot";
import { SERIES, STATUS } from "../theme";

export default function CommandCenter({ go }: { go: (id: string) => void }) {
  const ov = useApi("/api/overview");
  const map = useApi("/api/risk/map");
  const ctry = useApi("/api/risk/countries");
  const sup = useApi("/api/suppliers?limit=8");
  const delay = useApi("/api/models/delay_model/report");
  if (ov.error) return <ErrorBox error={ov.error} onRetry={ov.reload} />;
  if (!ov.data) return <Loading what="Loading command center" />;
  const o = ov.data;
  const choke = Object.entries(o.chokepoint_expected_loss as Record<string, number>).filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1]);
  const dc = Object.entries(o.dc_expected_loss as Record<string, number>).sort((a, b) => b[1] - a[1]);
  const auc = delay.data?.metrics?.lightgbm?.test?.roc_auc;
  const base = delay.data?.metrics?.baseline_mode_rate?.test?.roc_auc;
  return (
    <>
      <div className="top">
        <div>
          <h1>Command Center</h1>
          <p>90-day disruption exposure across a multi-tier network: country risk from real World Bank indicators, shipment
            risk from real order history, financial exposure from 10,000 Monte Carlo scenarios.</p>
        </div>
        <div className="top-r"><Provenance kind="mixed" /><button className="btn primary" onClick={() => go("scenarios")}>Run a what-if</button></div>
      </div>
      <div className="kpis">
        <Kpi label="Expected loss · 90 days" value={usd(o.expected_loss_90d)} hint={`${pct(o.expected_loss_90d / o.horizon_revenue_90d)} of ${usd(o.horizon_revenue_90d)} revenue`} />
        <Kpi label="95% VaR / CVaR" value={<>{usd(o.var95_90d)} <span className="muted" style={{ fontSize: 15 }}>/ {usd(o.cvar95_90d)}</span></>} hint="tail loss, 1-in-20 quarter" tone={STATUS.serious} />
        <Kpi label="Expected fill rate" value={pct(o.expected_fill_rate)} hint="revenue served under disruption" />
        <Kpi label="Suppliers at elevated risk" value={`${o.high_risk_suppliers} / ${o.suppliers}`} hint={`${o.single_sourced} single-sourced · P(90d) > 10%`} />
        <Kpi label="Delay model ROC-AUC (test)" value={auc ? auc.toFixed(3) : "–"} hint={base ? `baseline ${base.toFixed(3)} · real DataCo` : ""} />
        <Kpi label="Live risk signals" value={o.risk_signals} hint={o.risk_signals ? "GDELT + NOAA, NLP-extracted" : "run live ingestion to populate"} />
      </div>
      <div className="grid g-2-1">
        <Card title="Global risk picture" subtitle="Country risk index (real) · supplier & facility network (synthetic, sized by expected loss)" right={<button className="btn ghost" onClick={() => go("map")}>Open map →</button>}>
          {map.data && ctry.data ? <GlobeMap map={map.data} countries={ctry.data} height={720} /> : map.error ? <ErrorBox error={map.error} /> : <Loading />}
        </Card>
        <div className="grid">
          <Card title="Highest-exposure suppliers" subtitle="Expected 90-day loss attributed by Monte Carlo" right={<button className="btn ghost" onClick={() => go("suppliers")}>All →</button>}>
            {sup.data ? (
              <table className="t"><tbody>
                {sup.data.map((s: Any) => (
                  <tr key={s.id}>
                    <td><b>{s.name}</b><div className="tiny">{s.city}, {s.iso3} · T{s.tier} · {s.commodity}{s.single_source ? " · single-source" : ""}</div></td>
                    <td style={{ width: 90 }}><Bar value={s.expected_loss} max={sup.data[0].expected_loss} color={SERIES[1]} /></td>
                    <td className="n">{usd(s.expected_loss)}</td>
                  </tr>))}
              </tbody></table>) : <Loading />}
          </Card>
          <Card title="Chokepoint & DC exposure" subtitle="Expected 90-day loss">
            <Plot height={200} data={[{ type: "bar", orientation: "h", y: [...choke.map((c) => c[0]), ...dc.map((d) => `DC ${d[0]}`)].reverse(),
              x: [...choke.map((c) => c[1]), ...dc.map((d) => d[1])].reverse(), marker: { color: [...choke.map(() => SERIES[3]), ...dc.map(() => SERIES[2])].reverse() },
              hovertemplate: "%{y}: $%{x:,.0f}<extra></extra>" }]}
              layout={{ margin: { l: 150, r: 10, t: 4, b: 30 }, xaxis: { tickprefix: "$", tickformat: "~s" } }} />
          </Card>
        </div>
      </div>
      <div className="grid g2" style={{ marginTop: 16 }}>
        <Card title="Riskiest supplier countries" subtitle="Composite of World Bank LPI, WGI political stability, inflation, growth, trade openness (+ live signals)">
          {ctry.data ? (
            <table className="t"><thead><tr><th>Country</th><th>Risk</th><th className="n">LPI</th><th className="n">Pol. stab.</th><th className="n">Suppliers</th><th className="n">Exp. loss</th></tr></thead><tbody>
              {ctry.data.filter((c: Any) => c.n_suppliers > 0).sort((a: Any, b: Any) => (b.risk_score ?? 0) - (a.risk_score ?? 0)).slice(0, 8).map((c: Any) => (
                <tr key={c.iso3}><td>{c.name}</td><td><RiskBadge score={c.risk_score} /></td><td className="n">{c.lpi?.toFixed(2) ?? "–"}</td>
                  <td className="n">{c.pol_stab?.toFixed(2) ?? "–"}</td><td className="n">{c.n_suppliers}</td><td className="n">{usd(c.supplier_expected_loss)}</td></tr>))}
            </tbody></table>) : <Loading />}
        </Card>
        <Card title="Data freshness" subtitle="Latest run per source">
          <table className="t"><thead><tr><th>Source</th><th>Status</th><th>Finished</th></tr></thead><tbody>
            {(o.data_freshness as Any[]).map((r) => (
              <tr key={r.source}><td>{r.source}</td><td style={{ color: r.status === "success" ? STATUS.good : r.status === "failed" ? STATUS.critical : STATUS.warning }}>
                {r.status === "success" ? "✓" : r.status === "failed" ? "✕" : "!"} {r.status}</td><td className="muted">{String(r.finished_at).slice(0, 16)}</td></tr>))}
          </tbody></table>
          <p className="tiny" style={{ marginTop: 10 }}>{o.provenance.note}. Synthetic: {o.provenance.synthetic.join(", ")}.</p>
        </Card>
      </div>
    </>
  );
}
