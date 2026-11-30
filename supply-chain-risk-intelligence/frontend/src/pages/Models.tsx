import { useState } from "react";
import { useApi, usd, pct, num } from "../api";
import type { Any } from "../api";
import { Card, ErrorBox, Kpi, Loading, Provenance } from "../components/ui";
import { Plot } from "../components/Plot";
import { SERIES, STATUS } from "../theme";

const TABS = [["delay", "Delay & SHAP"], ["demand", "Demand"], ["gnn", "Graph neural nets"], ["causal", "Causal drivers"], ["rl", "RL agent"], ["nlp", "NLP extractor"], ["registry", "Registry"]] as const;

function Verdict({ ok, children }: { ok: boolean | null; children: React.ReactNode }) {
  return <div className={`callout ${ok === null ? "" : ok ? "good" : "warn"}`} style={{ marginBottom: 12 }}>{children}</div>;
}

function Delay() {
  const r = useApi("/api/models/delay_model/report");
  if (r.error) return <ErrorBox error={r.error} />;
  if (!r.data) return <Loading />;
  const m = r.data.metrics, L = m.lightgbm.test, B = m.baseline_mode_rate.test, X = m.xgboost.test, S = m.lightgbm.shift, D = m.delay_quantiles;
  const imp = Object.entries(r.data.shap_importance as Record<string, number>).slice(0, 15).reverse();
  const rel = r.data.reliability_test as Any[];
  const deps = Object.entries(r.data.shap_dependence as Record<string, Any>).slice(0, 4);
  return (<>
    <Verdict ok>LightGBM beats the point-in-time historical-rate baseline on the untouched test window: ROC-AUC {num(L.roc_auc, 3)} (95% CI {num(L.roc_auc_95ci[0], 3)}–{num(L.roc_auc_95ci[1], 3)})
      vs {num(B.roc_auc, 3)} ({num(B.roc_auc_95ci[0], 3)}–{num(B.roc_auc_95ci[1], 3)}); Brier {num(L.brier, 3)} vs {num(B.brier, 3)}. Calibrated (ECE {num(L.ece, 3)}).
      Performance holds in the regime-shift window (AUC {num(S.roc_auc, 3)}). Gains are real but moderate: shipping mode dominates lateness in this dataset.</Verdict>
    <div className="kpis">
      <Kpi label="Test ROC-AUC · LightGBM" value={num(L.roc_auc, 3)} hint={`XGBoost ${num(X.roc_auc, 3)} · baseline ${num(B.roc_auc, 3)}`} />
      <Kpi label="PR-AUC" value={num(L.pr_auc, 3)} hint={`base rate ${pct(L.base_rate)}`} />
      <Kpi label="Brier / log-loss" value={`${num(L.brier, 3)} / ${num(L.log_loss, 3)}`} hint={`baseline ${num(B.brier, 3)} / ${num(B.log_loss, 3)}`} />
      <Kpi label="Delay distribution RPS" value={num(D.test.rps, 4)} hint={`baseline ${num(D.baseline_mode_empirical_test.rps, 4)} (lower is better)`} />
      <Kpi label="Test rows" value={L.n.toLocaleString()} hint={`train ${r.data.splits.train?.toLocaleString()} · val ${r.data.splits.val?.toLocaleString()}`} />
    </div>
    <div className="grid g2">
      <Card title="Global SHAP importance" subtitle="mean |SHAP| on 3,000 test orders (log-odds)">
        <Plot height={380} data={[{ type: "bar", orientation: "h", y: imp.map((x) => x[0]), x: imp.map((x) => x[1]), marker: { color: SERIES[0] } }]} layout={{ margin: { l: 170, r: 10, t: 4, b: 30 } }} />
      </Card>
      <Card title="Reliability (test window)" subtitle="Predicted probability vs observed late rate – diagonal is perfect calibration">
        <Plot height={380} data={[{ type: "scatter", mode: "lines+markers", x: rel.map((b) => b.p_mean), y: rel.map((b) => b.y_rate), name: "LightGBM (isotonic)", line: { color: SERIES[0], width: 2 },
          marker: { size: rel.map((b) => 6 + 10 * Math.sqrt(b.n / Math.max(...rel.map((x) => x.n)))) }, text: rel.map((b) => `n=${b.n}`), hovertemplate: "pred %{x:.2f} · obs %{y:.2f} · %{text}<extra></extra>" },
          { type: "scatter", mode: "lines", x: [0, 1], y: [0, 1], line: { color: "#474747", dash: "dot" }, showlegend: false, hoverinfo: "skip" }]}
          layout={{ xaxis: { range: [0, 1], title: { text: "predicted" } }, yaxis: { range: [0, 1], title: { text: "observed" } } }} />
      </Card>
      {deps.map(([f, d]) => {
        const numeric = typeof d.x[0] === "number";
        return <Card key={f} title={`SHAP dependence: ${f}`}>
          <Plot height={220} data={[numeric ? { type: "scatter", mode: "markers", x: d.x, y: d.shap, marker: { size: 5, color: SERIES[0], opacity: 0.5 } }
            : { type: "box", x: d.x, y: d.shap, marker: { color: SERIES[0] }, line: { color: SERIES[0] } }]}
            layout={{ yaxis: { title: { text: "SHAP" } }, margin: { l: 52, r: 10, t: 4, b: 60 } }} />
        </Card>; })}
    </div>
    <Card title="Delay distribution model vs baseline" className="mt">
      <table className="t"><thead><tr><th>Window / model</th><th className="n">RPS</th><th className="n">Log-loss</th><th className="n">Pinball P10</th><th className="n">Pinball P50</th><th className="n">Pinball P90</th><th className="n">80% coverage</th><th className="n">MAE P50</th></tr></thead>
        <tbody>{[["Test · LightGBM multiclass", D.test], ["Test · per-mode empirical baseline", D.baseline_mode_empirical_test], ["Regime shift · LightGBM", D.shift]].map(([n, v]: Any) => (
          <tr key={n}><td>{n}</td><td className="n">{num(v.rps, 4)}</td><td className="n">{num(v.log_loss, 3)}</td><td className="n">{num(v.pinball_q10, 3)}</td><td className="n">{num(v.pinball_q50, 3)}</td>
            <td className="n">{num(v.pinball_q90, 3)}</td><td className="n">{pct(v.interval_80.coverage)}</td><td className="n">{num(v.mae_p50, 3)}</td></tr>))}</tbody></table>
      <p className="tiny">Delays take 7 integer values (−2…+4 days), so discrete quantile intervals over-cover by construction; RPS and log-loss are the proper scores.</p>
    </Card>
  </>);
}

function Demand() {
  const r = useApi("/api/models/demand_model/report");
  if (!r.data) return r.error ? <ErrorBox error={r.error} /> : <Loading />;
  const t = r.data.metrics.test, s = r.data.metrics.shift;
  const models = ["lightgbm_quantile", "moving_avg_4w", "seasonal_naive"];
  return (<>
    <Verdict ok={null}>Point accuracy: LightGBM ties the 4-week moving average (WAPE {pct(t.lightgbm_quantile.wape)} vs {pct(t.moving_avg_4w.wape)}) – DataCo demand is very stable.
      The model's value is in the uncertainty: better-calibrated 80% intervals ({pct(t.lightgbm_quantile.interval80_coverage, 0)} vs {pct(t.moving_avg_4w.interval80_coverage, 0)} coverage) and lower tail pinball loss.
      Every model fails after the Oct-2017 catalogue change (WAPE {pct(s.lightgbm_quantile.wape, 0)}) – that window is reported, not hidden.</Verdict>
    <Card title="Test and regime-shift metrics"><table className="t"><thead><tr><th>Window</th><th>Model</th><th className="n">WAPE</th><th className="n">Pinball P10</th><th className="n">Pinball P50</th><th className="n">Pinball P90</th><th className="n">80% coverage</th><th className="n">Interval width</th></tr></thead>
      <tbody>{[["test", t], ["shift", s]].flatMap(([w, m]: Any) => models.map((k) => (
        <tr key={w + k}><td>{w}</td><td>{k}</td><td className="n">{pct(m[k].wape)}</td><td className="n">{num(m[k].pinball_q10)}</td><td className="n">{num(m[k].pinball_q50)}</td>
          <td className="n">{num(m[k].pinball_q90)}</td><td className="n">{pct(m[k].interval80_coverage, 0)}</td><td className="n">{num(m[k].interval80_mean_width, 1)}</td></tr>)))}</tbody></table></Card>
  </>);
}

function Gnn() {
  const a = useApi("/api/models/gnn_surrogate/report");
  const b = useApi("/api/models/gnn_lane_real/report");
  if (!a.data) return a.error ? <ErrorBox error={a.error} /> : <Loading />;
  const t = a.data.metrics.test;
  const types = ["tier2", "tier1", "plant", "dc"].filter((k) => t[k]);
  const h = a.data.history as Any[];
  return (<>
    <Verdict ok>Disruption-propagation surrogate (GATv2, 3 layers) reproduces Monte Carlo node outage probabilities on {a.data.data.graphs.test} unseen networks:
      R² {num(t.all.gnn.r2, 3)}, MAE {num(t.all.gnn.mae, 3)}, vs an independent-failure analytic baseline with R² {num(t.all.independent_baseline.r2, 2)}. Training labels are synthetic (MC on randomised networks).</Verdict>
    <div className="grid g2">
      <Card title="Held-out networks by node type" right={<Provenance kind="synthetic" />}>
        <Plot height={260} data={[{ type: "bar", name: "GNN", x: types, y: types.map((k) => t[k].gnn.mae), marker: { color: SERIES[0] } },
          { type: "bar", name: "Independent baseline", x: types, y: types.map((k) => t[k].independent_baseline.mae), marker: { color: SERIES[1] } }]}
          layout={{ barmode: "group", yaxis: { title: { text: "MAE (probability)" } } }} />
        <table className="t"><thead><tr><th>Node type</th><th className="n">GNN R²</th><th className="n">GNN Spearman</th><th className="n">Baseline R²</th><th className="n">Nodes</th></tr></thead><tbody>
          {types.map((k) => <tr key={k}><td>{k}</td><td className="n">{num(t[k].gnn.r2, 3)}</td><td className="n">{num(t[k].gnn.spearman, 3)}</td><td className="n">{num(t[k].independent_baseline.r2, 2)}</td><td className="n">{t[k].n_nodes}</td></tr>)}</tbody></table>
      </Card>
      <Card title="Training curve" subtitle="Binary cross-entropy on soft MC labels">
        <Plot height={260} data={[{ type: "scatter", mode: "lines", name: "train", x: h.map((x) => x.epoch), y: h.map((x) => x.train_bce), line: { color: SERIES[0], width: 2 } },
          { type: "scatter", mode: "lines", name: "validation", x: h.map((x) => x.epoch), y: h.map((x) => x.val_bce), line: { color: SERIES[1], width: 2 } }]} layout={{ xaxis: { title: { text: "epoch" } } }} />
      </Card>
    </div>
    {b.data && <Card title="Real-data lane GNN (GraphSAGE on DataCo country/region/market graph)" right={<Provenance kind="real" />} className="mt">
      <Verdict ok={false}>Negative result, reported honestly: forecasting each country's test-window late rate, the GNN (weighted MAE {num(b.data.wmae.graphsage_gnn, 4)}) does <b>not</b> beat a global-mean baseline
        ({num(b.data.wmae.global_mean_baseline, 4)}). Country-level late rates in DataCo carry almost no geographic signal – consistent with the causal analysis. This model is not used in production.</Verdict>
      <Plot height={200} data={[{ type: "bar", orientation: "h", y: Object.keys(b.data.wmae), x: Object.values(b.data.wmae), marker: { color: Object.keys(b.data.wmae).map((k) => (k === "graphsage_gnn" ? SERIES[1] : SERIES[0])) } }]}
        layout={{ margin: { l: 180, r: 10, t: 4, b: 30 }, xaxis: { title: { text: "weighted MAE (lower is better)" } } }} />
    </Card>}
  </>);
}

function Causal() {
  const r = useApi("/api/causal");
  if (!r.data) return r.error ? <ErrorBox error={r.error} /> : <Loading />;
  const d = Object.entries(r.data.drivers as Record<string, Any>);
  return (<>
    <Verdict ok={null}>Double machine learning ({r.data.method}) on {r.data.sample.toLocaleString()} real shipments. Shipping mode is the only robust causal driver of lateness;
      destination logistics performance (LPI), political stability, weekend orders, basket size and discounts show no material effect once confounders are adjusted for.</Verdict>
    <div className="grid g2">
      <Card title="Effect on P(late), percentage points" subtitle="DML estimate ± 95% CI (dots) vs naive difference (×)">
        <Plot height={360} data={[
          { type: "scatter", mode: "markers", name: "DML estimate", y: d.map(([, v]) => v.description), x: d.map(([, v]) => 100 * v.estimate.theta),
            error_x: { type: "data", symmetric: false, array: d.map(([, v]) => 100 * (v.estimate.ci95[1] - v.estimate.theta)), arrayminus: d.map(([, v]) => 100 * (v.estimate.theta - v.estimate.ci95[0])), color: SERIES[0] },
            marker: { color: SERIES[0], size: 9 } },
          { type: "scatter", mode: "markers", name: "Naive difference", y: d.map(([, v]) => v.description), x: d.map(([, v]) => 100 * v.naive_difference), marker: { symbol: "x", color: SERIES[1], size: 9 } }]}
          layout={{ margin: { l: 280, r: 10, t: 4, b: 40 }, xaxis: { title: { text: "pp change in P(late)" }, zeroline: true } }} />
      </Card>
      <Card title="Refutation tests" subtitle="Placebo treatment → 0 · random common cause → unchanged · 70% subset → stable">
        <table className="t"><thead><tr><th>Driver</th><th className="n">θ (pp)</th><th className="n">p</th><th>Placebo</th><th>RCC</th><th>Subset</th><th>Verdict</th></tr></thead><tbody>
          {d.map(([k, v]) => <tr key={k}><td className="small">{v.description}</td><td className="n">{(100 * v.estimate.theta).toFixed(1)}</td><td className="n">{v.estimate.p_value < 1e-4 ? "<1e-4" : v.estimate.p_value.toFixed(3)}</td>
            {["placebo_passes", "rcc_passes", "subset_passes"].map((t) => <td key={t} style={{ color: v.refutation[t] ? STATUS.good : STATUS.critical }}>{v.refutation[t] ? "✓ pass" : "✕ fail"}</td>)}
            <td className="small">{v.verdict}</td></tr>)}</tbody></table>
        <p className="tiny">Identification assumes no unobserved confounding given the listed covariates (market, department, category, segment, payment, quantity, price, discount, basket size, time features, region/LPI as relevant).</p>
      </Card>
    </div>
  </>);
}

function Rl() {
  const r = useApi("/api/models/rl_sourcing_ppo/report");
  if (!r.data) return r.error ? <ErrorBox error={r.error} /> : <Loading />;
  const p = Object.entries(r.data.policies as Record<string, Any>);
  const ppo = r.data.policies.ppo;
  return (<>
    <Verdict ok={ppo.paired_diff_95ci[1] < 0}>PPO ({(r.data.timesteps / 1000).toFixed(0)}k steps) vs the best expert heuristic on {r.data.eval_episodes} held-out episodes:
      mean 26-week cost {usd(ppo.mean_cost)} vs {usd(r.data.policies.risk_aware_heuristic.mean_cost)}; paired difference {usd(ppo.paired_diff_vs_risk_aware)}
      (95% CI {usd(ppo.paired_diff_95ci[0])} to {usd(ppo.paired_diff_95ci[1])}).
      Trade-off: its worst-5% fill rate is {pct(ppo.p5_fill_rate, 1)} vs {pct(r.data.policies.risk_aware_heuristic.p5_fill_rate, 1)} for the heuristic – it saves cost partly by accepting more tail stock-out risk,
      so it is shown as decision support next to the heuristic, not as an autopilot. Environment economics are synthetic; demand is replayed from real DataCo series.</Verdict>
    <div className="grid g2">
      <Card title="Mean episode cost (±95% CI)" right={<Provenance kind="synthetic" />}>
        <Plot height={280} data={[{ type: "bar", x: p.map(([k]) => k), y: p.map(([, v]) => v.mean_cost), marker: { color: p.map(([k]) => (k === "ppo" ? SERIES[0] : "#4b5563")) },
          error_y: { type: "data", symmetric: false, array: p.map(([, v]) => v.cost_95ci[1] - v.mean_cost), arrayminus: p.map(([, v]) => v.mean_cost - v.cost_95ci[0]), color: "#9c9c9c" } }]}
          layout={{ yaxis: { tickprefix: "$", tickformat: "~s" } }} />
      </Card>
      <Card title="Service level">
        <Plot height={280} data={[{ type: "bar", name: "mean fill rate", x: p.map(([k]) => k), y: p.map(([, v]) => v.mean_fill_rate), marker: { color: SERIES[2] } },
          { type: "bar", name: "5th-percentile fill rate", x: p.map(([k]) => k), y: p.map(([, v]) => v.p5_fill_rate), marker: { color: SERIES[3] } }]}
          layout={{ barmode: "group", yaxis: { tickformat: ".0%", range: [0, 1] } }} />
      </Card>
    </div>
  </>);
}

function Nlp() {
  const r = useApi("/api/models/nlp_extractor/report");
  if (!r.data) return r.error ? <ErrorBox error={r.error} /> : <Loading />;
  const pc = Object.entries(r.data.per_category as Record<string, Any>);
  return (<>
    <div className="callout warn" style={{ marginBottom: 12 }}>{r.data.caveat} The rules were tuned while building this fixture, so treat it as a regression test – not field accuracy.
      Field accuracy requires labelling a sample of real GDELT headlines after ingestion.</div>
    <div className="kpis">
      <Kpi label="Category micro-F1" value={num(r.data.category_micro_f1, 3)} hint={`P ${num(r.data.category_micro_precision, 2)} · R ${num(r.data.category_micro_recall, 2)}`} />
      <Kpi label="Risk detection accuracy" value={pct(r.data.risk_detection.accuracy, 0)} hint={`${r.data.n_items} headlines`} />
      <Kpi label="Country attribution" value={pct(r.data.country_attribution_accuracy, 0)} />
      <Kpi label="De-escalation handled" value={r.data.deescalation_handled} />
    </div>
    <Card title="Per-category counts" right={<Provenance kind="fixture" />}><table className="t"><thead><tr><th>Category</th><th className="n">TP</th><th className="n">FP</th><th className="n">FN</th></tr></thead>
      <tbody>{pc.map(([k, v]) => <tr key={k}><td>{k}</td><td className="n">{v.tp}</td><td className="n">{v.fp}</td><td className="n">{v.fn}</td></tr>)}</tbody></table></Card>
  </>);
}

function Registry() {
  const r = useApi("/api/models");
  if (!r.data) return r.error ? <ErrorBox error={r.error} /> : <Loading />;
  return <Card title="Model registry" subtitle="Also tracked in MLflow (mlruns/mlflow.db) with params, metrics and artifacts">
    <table className="t"><thead><tr><th>Model</th><th>Version</th><th>Training data</th><th>Registered</th></tr></thead><tbody>
      {r.data.map((m: Any) => <tr key={m.name}><td><b>{m.name}</b></td><td className="mono">{m.version}</td><td><Provenance kind={m.data_kind} /></td><td className="muted">{m.registered_at?.slice(0, 16) ?? "–"}</td></tr>)}
    </tbody></table></Card>;
}

export default function Models() {
  const [tab, setTab] = useState<(typeof TABS)[number][0]>("delay");
  return (
    <>
      <div className="top"><div><h1>Model Performance & Explainability</h1>
        <p>Every model is evaluated once on data it never saw (chronological splits for real data, held-out seeds/networks for simulations)
          and compared with a baseline. Negative and modest results are shown as they are.</p></div></div>
      <div className="tabs">{TABS.map(([k, l]) => <button key={k} className={tab === k ? "on" : ""} onClick={() => setTab(k)}>{l}</button>)}</div>
      {tab === "delay" && <Delay />}{tab === "demand" && <Demand />}{tab === "gnn" && <Gnn />}{tab === "causal" && <Causal />}
      {tab === "rl" && <Rl />}{tab === "nlp" && <Nlp />}{tab === "registry" && <Registry />}
    </>
  );
}
