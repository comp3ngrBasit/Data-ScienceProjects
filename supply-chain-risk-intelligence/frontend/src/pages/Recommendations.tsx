import { useState } from "react";
import { api, useApi, usd, pct } from "../api";
import type { Any } from "../api";
import { Card, ErrorBox, Loading, Provenance, RiskBadge } from "../components/ui";
import { STATUS } from "../theme";

export default function Recommendations() {
  const recs = useApi("/api/recommendations");
  const [rlIn, setRlIn] = useState<Any>({ disrupted: {}, chokepoint_closed: false });
  const [rl, setRl] = useState<Any>(null);
  const [busy, setBusy] = useState(false);
  const askRl = (body = rlIn) => { setBusy(true); api("/api/rl/recommend", body).then(setRl).catch((e) => setRl({ error: e.message })).finally(() => setBusy(false)); };
  const toggleDown = (comp: string, k: number) => {
    const d = { ...rlIn.disrupted }; const cur: number[] = d[comp] ?? [];
    d[comp] = cur.includes(k) ? cur.filter((x) => x !== k) : [...cur, k];
    const nb = { ...rlIn, disrupted: d }; setRlIn(nb); askRl(nb);
  };
  return (
    <>
      <div className="top"><div><h1>Mitigation: Alternative Suppliers & Routes</h1>
        <p>Each action is valued by re-running the Monte Carlo engine with the mitigation in place (paired draws). Alternatives are real
          UN/LOCODE locations ranked by real country risk and chokepoint exposure. The RL agent recommends weekly sourcing decisions.</p></div>
        <div className="top-r"><Provenance kind="mixed" /></div></div>
      {recs.error ? <ErrorBox error={recs.error} onRetry={recs.reload} /> : !recs.data ? <Loading what="Valuing mitigations with Monte Carlo" /> : (
        <div className="grid g2">
          <Card title="Alternative-supplier recommendations" subtitle="Highest-exposure suppliers → qualify a second source">
            <div className="list">{recs.data.suppliers.map((r: Any) => (
              <div className="item" key={r.supplier_id}>
                <h4>{r.supplier} <span className="tiny">{r.supplier_id} · T{r.tier} · {r.location}</span></h4>
                <div className="small muted">{r.commodity} · P(disruption 90d) {pct(r.p_disruption_90d)} {r.single_source && <span style={{ color: STATUS.serious }}>· ◆ single-sourced</span>}</div>
                <div className="row" style={{ margin: "8px 0", gap: 18 }}>
                  <div><div className="tiny">Attributed exp. loss</div><b>{usd(r.expected_loss_usd)}</b></div>
                  <div><div className="tiny">Loss avoided by dual-sourcing</div><b style={{ color: STATUS.good }}>✓ {usd(r.expected_loss_avoided_usd)}</b>
                    <span className="tiny"> 95% CI {usd(r.avoided_95ci[0])}–{usd(r.avoided_95ci[1])}</span></div>
                  <div><div className="tiny">Δ CVaR95</div><b>{usd(r.cvar95_change_usd)}</b></div>
                </div>
                <table className="t"><thead><tr><th>Candidate location</th><th>Country risk</th><th className="n">Distance</th><th>Chokepoints on lane</th></tr></thead><tbody>
                  {r.candidate_alternatives.map((a: Any) => (
                    <tr key={a.locode}><td>{a.city}, {a.iso3} <span className="tiny">{a.locode}{a.already_in_network ? " · already used" : ""}</span></td>
                      <td><RiskBadge score={a.country_risk_index} /></td><td className="n">{a.distance_km_to_consumer?.toLocaleString() ?? "–"} km</td>
                      <td className="small">{a.chokepoints.length ? a.chokepoints.join(", ") : <span className="muted">none</span>}</td></tr>))}
                </tbody></table>
              </div>))}</div>
          </Card>
          <div className="grid" style={{ alignContent: "start" }}>
            <Card title="Alternative routing for chokepoint exposure" subtitle="Loss change if the chokepoint closes and the contingency route is used">
              <div className="list">{recs.data.routes.map((r: Any) => (
                <div className="item" key={r.chokepoint}>
                  <h4>{r.chokepoint}</h4>
                  <div className="small muted">{r.lanes_exposed} lanes · {usd(r.revenue_exposed_90d_usd)} revenue exposed (90d) · prior P(closure) {pct(r.p_closure_90d, 0)} ·
                    closure adds <b style={{ color: "#efefef" }}>{usd(r.loss_if_closed_delta_usd)}</b> expected loss</div>
                  {r.options.length ? <table className="t" style={{ marginTop: 6 }}><thead><tr><th>Contingency</th><th className="n">Transit vs normal</th><th className="n">Freight premium</th><th className="n">Loss change if closed</th></tr></thead><tbody>
                    {r.options.map((o: Any) => <tr key={o.option}><td>{o.option}</td><td className="n">{o.transit_days_vs_normal > 0 ? "+" : ""}{o.transit_days_vs_normal}d</td>
                      <td className="n">{o.freight_premium_pct.toFixed(0)}% <span className="tiny">≈{usd(o.est_freight_premium_usd_90d)}</span></td>
                      <td className="n" style={{ color: o.loss_change_if_closed_usd < 0 ? STATUS.good : undefined }}>
                        {o.transit_days_vs_normal === o.extra_days_if_closed_default ? <span className="tiny">= closure baseline</span> : usd(o.loss_change_if_closed_usd)}</td></tr>)}
                  </tbody></table> : <p className="tiny">No contingency routes configured.</p>}
                </div>))}</div>
            </Card>
            <Card title="RL sourcing agent (PPO)" subtitle="Weekly supplier / quantity / route decision for plant P01 – toggle disruptions to see it adapt"
              right={<button className="btn" disabled={busy} onClick={() => askRl()}>{busy ? "…" : rl ? "Refresh" : "Ask agent"}</button>}>
              <label className="row small" style={{ marginBottom: 8 }}><input type="checkbox" checked={rlIn.chokepoint_closed}
                onChange={(e) => { const nb = { ...rlIn, chokepoint_closed: e.target.checked }; setRlIn(nb); askRl(nb); }} /> Chokepoint closed on primary lanes</label>
              {!rl ? <p className="muted small">The agent was trained on 400k environment steps with real DataCo demand; see Models → RL for its benchmark against heuristics.</p>
                : rl.error ? <ErrorBox error={rl.error} /> : (
                <div className="list">{rl.recommendations.map((c: Any) => (
                  <div className="item" key={c.component}>
                    <h4>{c.component}</h4>
                    <div className="small"><b>{c.decision}</b></div>
                    <div className="tiny">Expert heuristic would pick {c.heuristic_choice}</div>
                    <div className="row" style={{ marginTop: 6 }}>{c.candidates.map((x: Any, k: number) => (
                      <button key={k} className={`chip ${x.disrupted ? "on" : ""}`} style={x.disrupted ? { borderColor: STATUS.critical, color: "#ffb3b3" } : undefined}
                        onClick={() => toggleDown(c.component, k)} title="toggle disruption">
                        {x.disrupted ? "⛔ " : ""}{x.supplier} · ${x.unit_cost} · {x.lead_weeks}w · {pct(x.p90, 0)}{x.choke_exposed ? " · ⚓" : ""}</button>))}</div>
                  </div>))}</div>)}
            </Card>
          </div>
        </div>)}
    </>
  );
}
