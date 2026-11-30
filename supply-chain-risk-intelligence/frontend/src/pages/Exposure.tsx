import { useEffect, useState } from "react";
import { api, usd, pct } from "../api";
import type { Any } from "../api";
import { Card, ErrorBox, Kpi, Loading, Provenance } from "../components/ui";
import { Plot } from "../components/Plot";
import { SERIES, STATUS } from "../theme";

export function LossHistogram({ runs, height = 280 }: { runs: { name: string; r: Any }[]; height?: number }) {
  return <Plot height={height} data={runs.map(({ name, r }, i) => {
    const e: number[] = r.histogram.edges; const mids = e.slice(0, -1).map((v, k) => (v + e[k + 1]) / 2);
    const tot = r.histogram.counts.reduce((a: number, b: number) => a + b, 0);
    return { type: "bar", name, x: mids, y: r.histogram.counts.map((c: number) => c / tot), marker: { color: SERIES[i] }, opacity: runs.length > 1 ? 0.75 : 1,
      hovertemplate: "loss ≈ $%{x:,.0f}<br>%{y:.1%} of scenarios<extra>" + name + "</extra>" };
  })} layout={{ barmode: "overlay", bargap: 0.05, xaxis: { tickprefix: "$", tickformat: "~s", title: { text: "90-day loss" } }, yaxis: { tickformat: ".0%", title: { text: "share of scenarios" } },
    shapes: runs.flatMap(({ r }, i) => [{ type: "line", x0: r.var95, x1: r.var95, yref: "paper", y0: 0, y1: 1, line: { color: SERIES[i], dash: "dash", width: 1.5 } }]),
    annotations: runs.map(({ r }, i) => ({ x: r.var95, y: 0.95 - i * 0.08, yref: "paper", text: `VaR95 ${usd(r.var95)}`, showarrow: false, xanchor: "left", font: { size: 10, color: SERIES[i] } })) }} />;
}

export default function Exposure() {
  const [r, setR] = useState<Any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [n, setN] = useState(10000);
  const run = () => { setR(null); api("/api/simulate", { scenario: { name: "baseline" }, n, seed: 42, save: false }).then(setR).catch((e) => setErr(e.message)); };
  useEffect(run, []); // eslint-disable-line react-hooks/exhaustive-deps
  if (err) return <ErrorBox error={err} />;
  return (
    <>
      <div className="top"><div><h1>Financial Exposure & Expected Loss</h1>
        <p>Monte Carlo over correlated supplier failures (Gaussian copula: global/region/country factors), log-normal outage durations,
          Leontief BOM propagation, chokepoint closures and DC safety stock. Revenue rates come from real DataCo sales mix (scaled).</p></div>
        <div className="top-r"><Provenance kind="mixed" />
          <select value={n} onChange={(e) => setN(+e.target.value)}>{[2000, 10000, 50000].map((x) => <option key={x} value={x}>{x.toLocaleString()} scenarios</option>)}</select>
          <button className="btn" onClick={run}>Re-run</button></div></div>
      {!r ? <Loading what="Simulating" /> : (<>
        <div className="kpis">
          <Kpi label="Expected loss (90d)" value={usd(r.expected_loss)} hint={`σ ${usd(r.std_loss)} · ${r.runtime_s}s for ${r.n.toLocaleString()} draws`} />
          <Kpi label="Median / P90 loss" value={`${usd(r.median_loss)} / ${usd(r.p90_loss)}`} />
          <Kpi label="VaR 95 / 99" value={`${usd(r.var95)} / ${usd(r.var99)}`} tone={STATUS.serious} />
          <Kpi label="CVaR 95 (expected shortfall)" value={usd(r.cvar95)} tone={STATUS.critical} />
          <Kpi label="Expected lost revenue" value={usd(r.expected_lost_revenue)} hint={`fill rate ${pct(r.expected_fill_rate)}`} />
          <Kpi label="P(any loss)" value={pct(r.p_any_loss)} />
        </div>
        <div className="grid g2">
          <Card title="Loss distribution" subtitle="Heavy right tail = correlated multi-supplier events"><LossHistogram runs={[{ name: "baseline", r }]} /></Card>
          <Card title="Loss attribution by supplier" subtitle="Top 15 suppliers by attributed expected loss">
            <Plot height={280} data={[{ type: "bar", orientation: "h", y: r.top_suppliers.map((s: Any) => s[0]).reverse(), x: r.top_suppliers.map((s: Any) => s[1]).reverse(),
              marker: { color: SERIES[1] }, hovertemplate: "%{y}: $%{x:,.0f}<extra></extra>" }]} layout={{ margin: { l: 60, r: 10, t: 4, b: 30 }, xaxis: { tickprefix: "$", tickformat: "~s" } }} />
          </Card>
          <Card title="By supplier country" subtitle="Attributed expected loss">
            {(() => { const c = Object.entries(r.country_expected_loss as Record<string, number>).filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1]);
              return <Plot height={260} data={[{ type: "bar", x: c.map((x) => x[0]), y: c.map((x) => x[1]), marker: { color: SERIES[0] }, hovertemplate: "%{x}: $%{y:,.0f}<extra></extra>" }]} layout={{ yaxis: { tickprefix: "$", tickformat: "~s" } }} />; })()}
          </Card>
          <Card title="Plant shortage & DC stock-out probability (90d)">
            <Plot height={260} data={[
              { type: "bar", name: "Plant P(shortage)", x: Object.keys(r.plant_p_shortage), y: Object.values(r.plant_p_shortage), marker: { color: SERIES[4] } },
              { type: "bar", name: "DC P(stock-out)", x: Object.keys(r.dc_p_stockout), y: Object.values(r.dc_p_stockout), marker: { color: SERIES[2] } }]}
              layout={{ yaxis: { tickformat: ".0%" } }} />
          </Card>
        </div>
        <Card title="Model assumptions" className="mt"><p className="small muted">
          Safety stock {r.scenario.safety_stock_days}d · raw-material buffer {r.scenario.raw_buffer_days}d · WIP buffer {r.scenario.wip_buffer_days}d ·
          surge capacity {r.scenario.surge_capacity}× · lost-margin rate {pct(r.scenario.lost_margin_rate, 0)} · expedite cost {pct(r.scenario.expedite_rate, 0)} of delayed revenue ·
          outage medians 21d (tier-1) / 28d (tier-2), σ<sub>log</sub> 0.8 · factor loadings global 0.05 / region 0.15 / country 0.30. All editable in What-if Simulation.</p></Card>
      </>)}
    </>
  );
}
