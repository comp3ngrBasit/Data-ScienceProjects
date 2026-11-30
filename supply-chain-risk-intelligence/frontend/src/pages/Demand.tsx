import { useState } from "react";
import { useApi } from "../api";
import type { Any } from "../api";
import { Card, ErrorBox, Kpi, Loading, Provenance } from "../components/ui";
import { Plot } from "../components/Plot";
import { SERIES } from "../theme";

export default function Demand() {
  const [dept, setDept] = useState("Apparel");
  const all = useApi("/api/demand/forecast");
  const d = useApi(`/api/demand/forecast?department=${encodeURIComponent(dept)}`, [dept]);
  const rep = useApi("/api/models/demand_model/report");
  if (d.error) return <ErrorBox error={d.error} />;
  const fc: Any[] = d.data?.forecast ?? [];
  const hist: Any[] = d.data?.history ?? [];
  const m = rep.data?.metrics?.test;
  const vol = rep.data?.volatility_by_department ?? {};
  return (
    <>
      <div className="top"><div><h1>Probabilistic Demand Forecast</h1>
        <p>Weekly units per department (real DataCo demand). LightGBM quantile models learn the residual over a 4-week moving average,
          giving P10/P50/P90 one week ahead. The Oct-2017 catalogue change is a structural break no model anticipates.</p></div>
        <div className="top-r"><Provenance kind="real" /></div></div>
      {m && <div className="kpis">
        <Kpi label="WAPE · LightGBM quantile (test)" value={(m.lightgbm_quantile.wape * 100).toFixed(1) + "%"} hint={`moving-avg ${(m.moving_avg_4w.wape * 100).toFixed(1)}% · seasonal-naive ${(m.seasonal_naive.wape * 100).toFixed(1)}%`} />
        <Kpi label="80% interval coverage" value={(m.lightgbm_quantile.interval80_coverage * 100).toFixed(0) + "%"} hint={`target 80% · moving-avg ${(m.moving_avg_4w.interval80_coverage * 100).toFixed(0)}%`} />
        <Kpi label="Pinball P90 (lower is better)" value={m.lightgbm_quantile.pinball_q90.toFixed(2)} hint={`moving-avg ${m.moving_avg_4w.pinball_q90.toFixed(2)}`} />
        <Kpi label="Regime-shift WAPE" value={(rep.data.metrics.shift.lightgbm_quantile.wape * 100).toFixed(0) + "%"} hint="all models fail – detect & retrain" tone="#f18a59" />
      </div>}
      <div className="filters">{(all.data?.departments ?? []).map((x: string) => <button key={x} className={`chip ${dept === x ? "on" : ""}`} onClick={() => setDept(x)}>{x}</button>)}</div>
      <Card title={`${dept} – weekly units`} subtitle="History (train) · one-step-ahead P10–P90 band and median (validation / test / regime-shift windows)">
        {!d.data ? <Loading /> : <Plot height={380} data={[
          { type: "scatter", mode: "lines", name: "P90", x: fc.map((r) => r.week), y: fc.map((r) => r.q90), line: { width: 0 }, showlegend: false, hoverinfo: "skip" },
          { type: "scatter", mode: "lines", name: "P10–P90 band", x: fc.map((r) => r.week), y: fc.map((r) => r.q10), fill: "tonexty", fillcolor: "rgba(51,140,237,0.18)", line: { width: 0 } },
          { type: "scatter", mode: "lines", name: "Forecast P50", x: fc.map((r) => r.week), y: fc.map((r) => r.q50), line: { color: SERIES[0], width: 2 } },
          { type: "scatter", mode: "lines", name: "Actual", x: [...hist.map((r) => r.week), ...fc.map((r) => r.week)], y: [...hist.map((r) => r.actual), ...fc.map((r) => r.actual)], line: { color: SERIES[1], width: 1.5 } },
        ]} layout={{ hovermode: "x unified", shapes: ["2016-10-01", "2017-04-01", "2017-10-01"].map((x) => ({ type: "line", x0: x, x1: x, yref: "paper", y0: 0, y1: 1, line: { color: "#474747", dash: "dot", width: 1 } })),
          annotations: [["2016-10-01", "val"], ["2017-04-01", "test"], ["2017-10-01", "regime shift"]].map(([x, t]) => ({ x, y: 1, yref: "paper", text: t, showarrow: false, xanchor: "left", font: { size: 10, color: "#9c9c9c" } })) }} />}
      </Card>
      <Card title="Demand volatility by department" subtitle="Mean relative forecast spread (P90−P10)/P50 on the test window" className="mt">
        <Plot height={240} data={[{ type: "bar", x: Object.keys(vol), y: Object.values(vol), marker: { color: SERIES[0] }, hovertemplate: "%{x}: %{y:.2f}<extra></extra>" }]} layout={{ yaxis: { title: { text: "relative spread" } } }} />
        <p className="tiny">Departments near zero had no sales in the test window (catalogue rotation in the source data).</p>
      </Card>
    </>
  );
}
