import { useState } from "react";
import { api, useApi, pct } from "../api";
import type { Any } from "../api";
import { Card, ErrorBox, Kpi, Loading, Provenance } from "../components/ui";
import { Plot } from "../components/Plot";
import { SERIES } from "../theme";

const MODES = ["Standard Class", "Second Class", "First Class", "Same Day"];
const MARKETS = ["Europe", "LATAM", "Pacific Asia", "USCA", "Africa"];

function ShapBars({ items }: { items: Any[] }) {
  const it = [...items].reverse();
  return <Plot height={260} data={[{ type: "bar", orientation: "h", y: it.map((x) => `${x.feature} = ${typeof x.value === "number" ? +x.value.toFixed(3) : x.value}`),
    x: it.map((x) => x.shap), marker: { color: it.map((x) => (x.shap > 0 ? SERIES[1] : SERIES[0])) },
    hovertemplate: "%{y}<br>SHAP %{x:+.3f} (log-odds)<extra></extra>" }]}
    layout={{ margin: { l: 230, r: 10, t: 4, b: 30 }, xaxis: { title: { text: "← lowers P(late) · raises P(late) →", font: { size: 11 } } } }} />;
}

export default function Shipments() {
  const [split, setSplit] = useState("test");
  const [mode, setMode] = useState("");
  const [market, setMarket] = useState("");
  const [minP, setMinP] = useState(0.5);
  const q = `/api/shipments/predictions?split=${split}&min_p=${minP}&limit=400${mode ? `&shipping_mode=${encodeURIComponent(mode)}` : ""}${market ? `&market=${encodeURIComponent(market)}` : ""}`;
  const preds = useApi(q, [q]);
  const summ = useApi(`/api/shipments/summary?split=${split}`, [split]);
  const [sel, setSel] = useState<number | null>(null);
  const exp = useApi(sel ? `/api/shipments/${sel}/explain` : null, [sel]);
  const [form, setForm] = useState<Any>({ shipping_mode: "Standard Class", market: "Europe", order_region: "Western Europe", country_iso3: "DEU",
    department: "Fan Shop", category: "Cleats", scheduled_days: 4, product_price: 59.99, quantity: 1, order_datetime: "2017-09-15T14:30" });
  const [scored, setScored] = useState<Any>(null);
  const [busy, setBusy] = useState(false);
  const score = () => { setBusy(true); api("/api/shipments/predict", { ...form, order_datetime: form.order_datetime + ":00" }).then(setScored).finally(() => setBusy(false)); };
  const w = summ.data?.weekly ?? [];
  return (
    <>
      <div className="top"><div><h1>Shipment Delay & Disruption Predictions</h1>
        <p>Calibrated P(late) and full delay-day distribution for every order line in the held-out windows of the real DataCo history
          (test: Apr–Sep 2017; regime-shift: Oct 2017–Jan 2018). Features are strictly point-in-time.</p></div>
        <div className="top-r"><Provenance kind="real" /></div></div>
      <div className="filters">
        {["test", "shift"].map((s) => <button key={s} className={`chip ${split === s ? "on" : ""}`} onClick={() => setSplit(s)}>{s === "test" ? "Test window" : "Regime-shift window"}</button>)}
        <select value={mode} onChange={(e) => setMode(e.target.value)}><option value="">All shipping modes</option>{MODES.map((m) => <option key={m}>{m}</option>)}</select>
        <select value={market} onChange={(e) => setMarket(e.target.value)}><option value="">All markets</option>{MARKETS.map((m) => <option key={m}>{m}</option>)}</select>
        <label className="row small">P(late) ≥ <input type="range" min={0} max={0.95} step={0.05} value={minP} onChange={(e) => setMinP(+e.target.value)} /> {pct(minP, 0)}</label>
      </div>
      <div className="grid g2">
        <Card title="Predicted vs actual late rate, weekly" subtitle="Mean calibrated P(late) vs observed share late">
          {summ.data ? <Plot height={260} data={[
            { type: "scatter", mode: "lines", name: "Predicted", x: w.map((r: Any) => r.week), y: w.map((r: Any) => r.predicted), line: { color: SERIES[0], width: 2 } },
            { type: "scatter", mode: "lines", name: "Actual", x: w.map((r: Any) => r.week), y: w.map((r: Any) => r.actual), line: { color: SERIES[1], width: 2 } }]}
            layout={{ yaxis: { tickformat: ".0%", range: [0.3, 0.8] }, hovermode: "x unified" }} /> : <Loading />}
        </Card>
        <Card title="By shipping mode" subtitle="Shipping mode is the dominant causal driver (see Models → Causal)">
          {summ.data ? <Plot height={260} data={[
            { type: "bar", name: "Predicted", x: summ.data.by_mode.map((r: Any) => r.shipping_mode), y: summ.data.by_mode.map((r: Any) => r.predicted), marker: { color: SERIES[0] } },
            { type: "bar", name: "Actual", x: summ.data.by_mode.map((r: Any) => r.shipping_mode), y: summ.data.by_mode.map((r: Any) => r.actual), marker: { color: SERIES[1] } }]}
            layout={{ yaxis: { tickformat: ".0%" }, barmode: "group" }} /> : <Loading />}
        </Card>
      </div>
      <div className="grid g-2-1" style={{ marginTop: 16 }}>
        <Card title="At-risk order lines" subtitle="Click a row for its SHAP explanation">
          {preds.error ? <ErrorBox error={preds.error} /> : !preds.data ? <Loading /> : (
            <div className="scroll"><table className="t"><thead><tr><th>Order item</th><th>Date</th><th>Mode</th><th>Destination</th><th>Dept.</th>
              <th className="n">Sched.</th><th className="n">P(late)</th><th className="n">Delay P10–P90</th><th className="n">Actual</th></tr></thead>
              <tbody>{preds.data.map((r: Any) => (
                <tr key={r.order_item_id} className={r.order_item_id === sel ? "sel" : ""} onClick={() => setSel(r.order_item_id)} style={{ cursor: "pointer" }}>
                  <td className="mono">{r.order_item_id}</td><td className="muted">{String(r.order_date).slice(0, 10)}</td><td>{r.shipping_mode}</td>
                  <td>{r.order_region} <span className="tiny">{r.country_iso3}</span></td><td>{r.department}</td><td className="n">{r.scheduled_days}d</td>
                  <td className="n"><b>{pct(r.p_late, 0)}</b></td><td className="n">{r.delay_q10 > 0 ? "+" : ""}{r.delay_q10} … {r.delay_q90 > 0 ? "+" : ""}{r.delay_q90}d</td>
                  <td className="n">{r.late ? <span style={{ color: "#f18a59" }}>late +{r.real_days - r.scheduled_days}d</span> : <span className="muted">on time</span>}</td></tr>))}
              </tbody></table></div>)}
        </Card>
        <Card title={sel ? `Why order item ${sel}?` : "Explanation"} subtitle="Top SHAP contributions to P(late)">
          {!sel ? <p className="muted small">Select an order line.</p> : exp.error ? <ErrorBox error={exp.error} /> : !exp.data ? <Loading /> : (<>
            <div className="kpis" style={{ gridTemplateColumns: "1fr 1fr" }}>
              <Kpi label="Predicted P(late)" value={pct(exp.data.prediction.p_late, 0)} hint={`median delay ${exp.data.prediction.delay_q50 > 0 ? "+" : ""}${exp.data.prediction.delay_q50}d`} />
              <Kpi label="Actual" value={exp.data.actual.late ? "Late" : "On time"} hint={`${exp.data.actual.delay_days > 0 ? "+" : ""}${exp.data.actual.delay_days} days vs schedule`} />
            </div>
            <ShapBars items={exp.data.explanation} />
            <Plot height={150} data={[{ type: "bar", x: Object.keys(exp.data.prediction.delay_dist), y: Object.values(exp.data.prediction.delay_dist), marker: { color: SERIES[0] },
              hovertemplate: "%{x} days: %{y:.1%}<extra></extra>" }]} layout={{ xaxis: { title: { text: "delay vs schedule (days)" } }, yaxis: { tickformat: ".0%" }, margin: { l: 44, r: 8, t: 4, b: 40 } }} />
          </>)}
        </Card>
      </div>
      <Card title="Score a new order" subtitle="Uses the latest point-in-time lane statistics and destination macro data" className="mt">
        <div className="filters">
          <label className="f">Mode<select value={form.shipping_mode} onChange={(e) => setForm({ ...form, shipping_mode: e.target.value })}>{MODES.map((m) => <option key={m}>{m}</option>)}</select></label>
          <label className="f">Market<select value={form.market} onChange={(e) => setForm({ ...form, market: e.target.value })}>{MARKETS.map((m) => <option key={m}>{m}</option>)}</select></label>
          <label className="f">Region<input value={form.order_region} onChange={(e) => setForm({ ...form, order_region: e.target.value })} /></label>
          <label className="f">Country (ISO3)<input value={form.country_iso3} size={5} onChange={(e) => setForm({ ...form, country_iso3: e.target.value.toUpperCase() })} /></label>
          <label className="f">Department<input value={form.department} onChange={(e) => setForm({ ...form, department: e.target.value })} /></label>
          <label className="f">Scheduled days<input type="number" value={form.scheduled_days} min={0} max={6} onChange={(e) => setForm({ ...form, scheduled_days: +e.target.value })} /></label>
          <label className="f">Order time<input type="datetime-local" value={form.order_datetime} onChange={(e) => setForm({ ...form, order_datetime: e.target.value })} /></label>
          <button className="btn primary" disabled={busy} onClick={score}>{busy ? "Scoring…" : "Predict"}</button>
        </div>
        {scored && <div className="grid g-1-2"><div className="kpis" style={{ gridTemplateColumns: "1fr" }}>
          <Kpi label="P(late)" value={pct(scored.prediction.p_late, 0)} hint={`delay P10/P50/P90: ${scored.prediction.delay_q10} / ${scored.prediction.delay_q50} / ${scored.prediction.delay_q90} days`} /></div>
          <ShapBars items={scored.explanation} /></div>}
      </Card>
    </>
  );
}
