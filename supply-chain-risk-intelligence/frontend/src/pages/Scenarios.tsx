import { useState } from "react";
import { api, useApi, usd, pct } from "../api";
import type { Any } from "../api";
import { Card, ErrorBox, Kpi, Loading, Provenance } from "../components/ui";
import { Plot } from "../components/Plot";
import { LossHistogram } from "./Exposure";
import { SERIES } from "../theme";

const CHOKES = ["Suez Canal / Red Sea", "Panama Canal", "Strait of Malacca", "Taiwan Strait", "Strait of Hormuz"];
const COUNTRIES = ["CHN", "TWN", "KOR", "JPN", "VNM", "IND", "BGD", "PAK", "TUR", "MEX", "USA", "MYS", "THA", "IDN", "BRA", "DEU", "SAU"];
const empty = () => ({ name: "Custom scenario", country_p_multiplier: {}, country_force_outage_days: {}, chokepoint_prob: {}, chokepoint_extra_days: {},
  dual_source: [] as string[], safety_stock_days: 21, raw_buffer_days: 10, surge_capacity: 1.25, demand_multiplier: 1, duration_multiplier: 1 });

function Delta({ v, money = true, invert = false }: { v: number; money?: boolean; invert?: boolean }) {
  const bad = invert ? v < 0 : v > 0;
  return <span className={bad ? "delta-up" : "delta-down"}>{v > 0 ? "▲ +" : v < 0 ? "▼ " : ""}{money ? usd(v) : pct(v)}</span>;
}

export default function Scenarios() {
  const presets = useApi("/api/scenarios/presets");
  const sups = useApi("/api/suppliers?limit=15");
  const hist = useApi("/api/simulations?limit=15");
  const [sc, setSc] = useState<Any>(empty());
  const [res, setRes] = useState<Any>(null);
  const [gnn, setGnn] = useState<Any>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [n, setN] = useState(10000);
  const set = (k: string, v: Any) => setSc({ ...sc, [k]: v });
  const run = async () => {
    setBusy(true); setErr(null); setGnn(null);
    try {
      const r = await api("/api/simulate/compare", { scenario: sc, n, seed: 42 });
      setRes(r);
      await api("/api/simulate", { scenario: sc, n: 2000, seed: 42, save: true });
      hist.reload();
    } catch (e: Any) { setErr(e.message); } finally { setBusy(false); }
  };
  const runGnn = async () => {
    setBusy(true);
    try { setGnn(await api("/api/network/propagate", { scenario: sc, validate_with_mc: true })); } catch (e: Any) { setErr(e.message); } finally { setBusy(false); }
  };
  const toggleMap = (k: string, key: string, val: number) => {
    const m = { ...sc[k] }; if (m[key] !== undefined) delete m[key]; else m[key] = val; set(k, m);
  };
  return (
    <>
      <div className="top"><div><h1>What-if Simulation & Scenario Comparison</h1>
        <p>Stress the network and compare against baseline with common random numbers – the delta is the scenario's effect, not
          sampling noise. The GNN surrogate gives an instant node-level propagation view, checked against Monte Carlo.</p></div>
        <div className="top-r"><Provenance kind="mixed" /></div></div>
      <div className="grid g-1-2">
        <Card title="Scenario builder">
          <div className="row" style={{ marginBottom: 10 }}>
            {presets.data && Object.entries(presets.data).map(([k, p]: [string, Any]) => (
              <button key={k} className="chip" onClick={() => setSc({ ...empty(), ...p })}>{p.name}</button>))}
            <button className="chip" onClick={() => setSc(empty())}>Reset</button>
          </div>
          <label className="f" style={{ marginBottom: 10 }}>Name<input value={sc.name} onChange={(e) => set("name", e.target.value)} /></label>
          <div className="small muted">Chokepoint closed for the quarter</div>
          <div className="row" style={{ margin: "6px 0 12px" }}>{CHOKES.map((c) => (
            <button key={c} className={`chip ${sc.chokepoint_prob[c] ? "on" : ""}`} onClick={() => toggleMap("chokepoint_prob", c, 1)}>{c}</button>))}</div>
          <div className="small muted">Country hazard shock (×3) · click twice for 45-day forced outage</div>
          <div className="row" style={{ margin: "6px 0 12px" }}>{COUNTRIES.map((c) => {
            const shock = sc.country_p_multiplier[c] !== undefined, out = sc.country_force_outage_days[c] !== undefined;
            return <button key={c} className={`chip ${shock || out ? "on" : ""}`} onClick={() => {
              if (!shock && !out) set("country_p_multiplier", { ...sc.country_p_multiplier, [c]: 3 });
              else if (shock) { const m = { ...sc.country_p_multiplier }; delete m[c]; setSc({ ...sc, country_p_multiplier: m, country_force_outage_days: { ...sc.country_force_outage_days, [c]: 45 } }); }
              else { const m = { ...sc.country_force_outage_days }; delete m[c]; set("country_force_outage_days", m); }
            }}>{c}{shock ? " ×3" : out ? " ⛔45d" : ""}</button>; })}</div>
          {[["safety_stock_days", "DC safety stock (days)", 0, 60, 1], ["raw_buffer_days", "Raw-material buffer (days)", 0, 40, 1],
            ["surge_capacity", "Surge capacity of surviving sources (×)", 1, 2, 0.05], ["demand_multiplier", "Demand multiplier", 0.5, 2, 0.05],
            ["duration_multiplier", "Outage duration multiplier", 0.5, 3, 0.1]].map(([k, l, lo, hi, st]) => (
            <label key={k as string} className="f" style={{ marginBottom: 8 }}>{l}: <b style={{ color: "#efefef" }}>{sc[k as string]}</b>
              <input type="range" min={lo as number} max={hi as number} step={st as number} value={sc[k as string]} onChange={(e) => set(k as string, +e.target.value)} /></label>))}
          <div className="small muted">Qualify a second source for</div>
          <div className="row" style={{ margin: "6px 0 12px" }}>{(sups.data ?? []).map((s: Any) => (
            <button key={s.id} className={`chip ${sc.dual_source.includes(s.id) ? "on" : ""}`} title={s.name}
              onClick={() => set("dual_source", sc.dual_source.includes(s.id) ? sc.dual_source.filter((x: string) => x !== s.id) : [...sc.dual_source, s.id])}>{s.id}</button>))}</div>
          <div className="row">
            <select value={n} onChange={(e) => setN(+e.target.value)}>{[5000, 10000, 50000].map((x) => <option key={x} value={x}>{x.toLocaleString()} draws</option>)}</select>
            <button className="btn primary" disabled={busy} onClick={run}>{busy ? "Running…" : "Run Monte Carlo vs baseline"}</button>
            <button className="btn" disabled={busy} onClick={runGnn}>GNN instant propagation</button>
          </div>
          {err && <ErrorBox error={err} />}
        </Card>
        <div className="grid">
          {!res ? <Card title="Results"><p className="muted">Pick a preset or build a scenario, then run.</p></Card> : (<>
            <div className="kpis">
              <Kpi label="Δ Expected loss" value={<Delta v={res.delta.expected_loss} />} hint={`95% CI ${usd(res.delta.expected_loss_95ci[0])} … ${usd(res.delta.expected_loss_95ci[1])}`} />
              <Kpi label="Δ VaR 95" value={<Delta v={res.delta.var95} />} />
              <Kpi label="Δ CVaR 95" value={<Delta v={res.delta.cvar95} />} />
              <Kpi label="Δ Fill rate" value={<Delta v={res.delta.fill_rate} money={false} invert />} hint={`${pct(res.baseline.expected_fill_rate)} → ${pct(res.scenario.expected_fill_rate)}`} />
            </div>
            <Card title="Loss distribution: baseline vs scenario" subtitle={`${res.scenario.n.toLocaleString()} paired draws · ${res.runtime_s}s`}>
              <LossHistogram runs={[{ name: "Baseline", r: res.baseline }, { name: res.scenario.scenario.name, r: res.scenario }]} />
            </Card>
            <Card title="Where the change lands">
              <table className="t"><thead><tr><th>Metric</th><th className="n">Baseline</th><th className="n">Scenario</th><th className="n">Δ</th></tr></thead><tbody>
                {["expected_loss", "median_loss", "p90_loss", "var95", "var99", "cvar95", "expected_lost_revenue"].map((k) => (
                  <tr key={k}><td>{k.replace(/_/g, " ")}</td><td className="n">{usd(res.baseline[k])}</td><td className="n">{usd(res.scenario[k])}</td><td className="n"><Delta v={res.scenario[k] - res.baseline[k]} /></td></tr>))}
                {Object.keys(res.baseline.dc_expected_loss).map((k) => (
                  <tr key={k}><td>DC {k} expected loss</td><td className="n">{usd(res.baseline.dc_expected_loss[k])}</td><td className="n">{usd(res.scenario.dc_expected_loss[k])}</td>
                    <td className="n"><Delta v={res.scenario.dc_expected_loss[k] - res.baseline.dc_expected_loss[k]} /></td></tr>))}
              </tbody></table>
            </Card></>)}
          {gnn && <Card title="GNN surrogate vs Monte Carlo (node outage probability)" subtitle={`GNN ${gnn.gnn_ms} ms · MC ${gnn.mc_ms} ms (4k draws) · MAE ${gnn.agreement.mae.toFixed(3)} · r = ${gnn.agreement.corr.toFixed(3)}`}>
            <Plot height={300} data={[{ type: "scatter", mode: "markers", x: gnn.nodes.map((x: Any) => x.p_mc), y: gnn.nodes.map((x: Any) => x.p_gnn), text: gnn.nodes.map((x: Any) => x.id),
              marker: { color: gnn.nodes.map((x: Any) => (x.id.startsWith("S2") ? SERIES[3] : x.id.startsWith("S1") ? SERIES[1] : x.id.startsWith("P") ? SERIES[4] : SERIES[2])), size: 9, line: { color: "#161a21", width: 2 } },
              hovertemplate: "%{text}<br>MC %{x:.1%} · GNN %{y:.1%}<extra></extra>" },
              { type: "scatter", mode: "lines", x: [0, 1], y: [0, 1], line: { color: "#474747", dash: "dot" }, hoverinfo: "skip", showlegend: false }]}
              layout={{ showlegend: false, xaxis: { title: { text: "Monte Carlo" }, tickformat: ".0%", range: [0, 1] }, yaxis: { title: { text: "GNN surrogate" }, tickformat: ".0%", range: [0, 1] } }} />
            <div className="legend-dots"><span><i style={{ background: SERIES[3] }} />Tier-2</span><span><i style={{ background: SERIES[1] }} />Tier-1</span><span><i style={{ background: SERIES[4] }} />Plants</span><span><i style={{ background: SERIES[2] }} />DCs</span></div>
          </Card>}
        </div>
      </div>
      <Card title="Simulation history" subtitle="Persisted runs (database)" className="mt">
        {hist.error ? <ErrorBox error={hist.error} /> : !hist.data ? <Loading /> : (
          <table className="t"><thead><tr><th>#</th><th>When</th><th>Scenario</th><th className="n">Draws</th><th className="n">Expected loss</th><th className="n">VaR95</th><th className="n">CVaR95</th><th className="n">Fill rate</th></tr></thead>
            <tbody>{hist.data.map((h: Any) => { const s = typeof h.summary === "string" ? JSON.parse(h.summary) : h.summary; return (
              <tr key={h.id}><td>{h.id}</td><td className="muted">{String(h.created_at).slice(0, 16)}</td><td>{h.name}</td><td className="n">{h.n_scenarios}</td>
                <td className="n">{usd(s.expected_loss)}</td><td className="n">{usd(s.var95)}</td><td className="n">{usd(s.cvar95)}</td><td className="n">{pct(s.expected_fill_rate)}</td></tr>); })}</tbody></table>)}
      </Card>
    </>
  );
}
