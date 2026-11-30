"""AI-generated executive intelligence report.

The facts section is assembled deterministically from live platform outputs (risk index, Monte Carlo,
model reports, NLP signals, recommendations) so every number is traceable. If an LLM key is configured,
Claude rewrites the narrative from those facts only (instructed not to add numbers); otherwise a
template narrative is used. Both are stored with `generator` = llm | template.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

import pandas as pd

from scrip.config import get_settings
from scrip.db.session import get_engine

log = logging.getLogger(__name__)


def _usd(x: float) -> str:
    sg, a = ("-" if x < 0 else ""), abs(x)
    return f"{sg}${a/1e6:,.2f}M" if a >= 1e6 else f"{sg}${a/1e3:,.0f}K"


def _load(name: str) -> dict:
    p = get_settings().reports_dir / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def collect_facts(state, recs: list[dict] | None = None, routes: list[dict] | None = None) -> dict:
    mc = state.baseline_mc
    cr = state.country_risk
    sup = state.network.suppliers.set_index("id")
    top_sup = sorted(mc["supplier_expected_loss"].items(), key=lambda kv: -kv[1])[:5]
    try:
        sig = pd.read_sql("SELECT category, iso3, severity, text, published_at FROM risk_signal ORDER BY severity DESC", get_engine())
    except Exception:  # noqa: BLE001
        sig = pd.DataFrame()
    exposed = cr[cr.iso3.isin(state.network.suppliers.iso3)].dropna(subset=["risk_score"]).head(5)
    delay = _load("delay_model").get("metrics", {})
    causal = _load("causal_drivers").get("drivers", {})
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "exposure": {k: mc[k] for k in ("expected_loss", "var95", "cvar95", "expected_fill_rate", "horizon_revenue")},
        "top_suppliers": [{"id": k, "name": sup.loc[k, "name"], "location": f"{sup.loc[k, 'city']}, {sup.loc[k, 'iso3']}",
                           "tier": int(sup.loc[k, "tier"]), "expected_loss": v,
                           "single_source": bool(sup.loc[k, "single_source"])} for k, v in top_sup],
        "chokepoints": sorted(mc["chokepoint_expected_loss"].items(), key=lambda kv: -kv[1])[:3],
        "riskiest_supplier_countries": exposed[["iso3", "name", "risk_score"]].to_dict("records"),
        "signals": {"count": int(len(sig)), "by_category": sig.category.value_counts().to_dict() if len(sig) else {},
                    "top": sig.head(5).to_dict("records") if len(sig) else []},
        "delay_model": {"test_auc": delay.get("lightgbm", {}).get("test", {}).get("roc_auc"),
                        "baseline_auc": delay.get("baseline_mode_rate", {}).get("test", {}).get("roc_auc")},
        "causal": {k: {"theta": v["estimate"]["theta"], "verdict": v["verdict"], "desc": v["description"]}
                   for k, v in causal.items()},
        "recommendations": (recs or [])[:3], "routes": (routes or [])[:2],
    }


def template_markdown(f: dict) -> str:
    e = f["exposure"]
    lines = [f"# Supply Chain Risk Intelligence Brief",
             f"_Generated {f['generated_at']} UTC · 90-day horizon · enterprise network is a synthetic model anchored on real data_", "",
             "## Bottom line",
             f"- **Expected loss (90d): {_usd(e['expected_loss'])}** on {_usd(e['horizon_revenue'])} of revenue; "
             f"95% VaR {_usd(e['var95'])}, CVaR {_usd(e['cvar95'])}. Expected fill rate {e['expected_fill_rate']:.1%}.",
             ]
    if f["top_suppliers"]:
        t = f["top_suppliers"][0]
        lines.append(f"- Largest single exposure: **{t['name']}** ({t['location']}, tier {t['tier']}"
                     f"{', single-sourced' if t['single_source'] else ''}) – {_usd(t['expected_loss'])} expected loss.")
    if f["chokepoints"]:
        c = f["chokepoints"][0]
        lines.append(f"- Top logistics chokepoint exposure: **{c[0]}** ({_usd(c[1])} expected loss).")
    lines += ["", "## Where the risk sits", "| Supplier | Location | Tier | Expected loss | Single-sourced |", "|---|---|---|---|---|"]
    lines += [f"| {t['name']} | {t['location']} | {t['tier']} | {_usd(t['expected_loss'])} | {'yes' if t['single_source'] else 'no'} |"
              for t in f["top_suppliers"]]
    if f["riskiest_supplier_countries"]:
        lines += ["", "Highest country risk among supplier locations (World Bank LPI, WGI political stability, macro): " +
                  ", ".join(f"{c['name']} ({c['risk_score']:.0f}/100)" for c in f["riskiest_supplier_countries"]) + "."]
    s = f["signals"]
    lines += ["", "## Live intelligence"]
    if s["count"]:
        lines.append(f"{s['count']} risk signals extracted from news/weather feeds: " +
                     ", ".join(f"{k} {v}" for k, v in s["by_category"].items()) + ".")
        lines += [f"- [{x['category']}] {x['text']} ({x.get('iso3') or 'global'})" for x in s["top"]]
    else:
        lines.append("No live signals ingested yet – run `ingest` for GDELT and NOAA to populate this section.")
    lines += ["", "## What actually drives delays (causal analysis, real shipment history)"]
    for k, v in f["causal"].items():
        lines.append(f"- {v['desc']}: {v['theta']*100:+.1f} pp late-delivery probability – *{v['verdict']}*.")
    if f["delay_model"]["test_auc"]:
        lines.append(f"\nDelay model on the held-out test window: ROC-AUC {f['delay_model']['test_auc']:.3f} vs "
                     f"{f['delay_model']['baseline_auc']:.3f} for the historical-rate baseline.")
    lines += ["", "## Recommended actions"]
    for r in f["recommendations"]:
        lines.append(f"1. **{r['action']} for {r['supplier']}** ({r['location']}): avoids ~{_usd(r['expected_loss_avoided_usd'])} "
                     f"expected loss (95% CI {_usd(r['avoided_95ci'][0])}–{_usd(r['avoided_95ci'][1])}). "
                     + (f"Candidates: {', '.join(a['city'] + ' ' + a['iso3'] for a in r['candidate_alternatives'][:3])}." if r['candidate_alternatives'] else ""))
    for r in f["routes"]:
        better = [o for o in r["options"] if o["loss_change_if_closed_usd"] < 0]
        if better:
            o = min(better, key=lambda o: o["loss_change_if_closed_usd"] + o["est_freight_premium_usd_90d"])
            lines.append(f"1. **Pre-book contingency routing for {r['chokepoint']}** ({r['lanes_exposed']} lanes, "
                         f"{_usd(r['revenue_exposed_90d_usd'])} revenue exposed): '{o['option']}' cuts closure loss by "
                         f"{_usd(-o['loss_change_if_closed_usd'])} for ~{_usd(o['est_freight_premium_usd_90d'])} freight premium.")
    lines += ["", "## Caveats",
              "- Supplier identities, BOM links and supplier economics are synthetic; country indicators, geography, demand and shipment history are real.",
              "- Supplier disruption probabilities come from a prior hazard model, not from observed supplier failures.",
              "- Monte Carlo results depend on stated assumptions (buffers, surge capacity, correlation, chokepoint priors) – see /docs."]
    return "\n".join(lines)


def generate(state, recs=None, routes=None, use_llm: bool = True) -> dict:
    s = get_settings()
    facts = collect_facts(state, recs, routes)
    md = template_markdown(facts)
    generator = "template"
    if use_llm and s.anthropic_api_key:
        import httpx
        try:
            r = httpx.post("https://api.anthropic.com/v1/messages", timeout=60,
                           headers={"x-api-key": s.anthropic_api_key, "anthropic-version": "2023-06-01"},
                           json={"model": s.llm_model, "max_tokens": 1800, "messages": [{"role": "user", "content":
                                 "Rewrite this supply-chain risk brief for a COO in crisp executive prose. Keep the markdown "
                                 "structure, keep every number exactly as given, do not add any new numbers, facts or "
                                 "claims, and keep the caveats section verbatim.\n\n" + md}]})
            r.raise_for_status()
            md, generator = r.json()["content"][0]["text"], "llm"
        except Exception as e:  # noqa: BLE001
            log.warning("LLM report generation failed (%s); using template", e)
    return {"title": f"Supply Chain Risk Brief – {facts['generated_at'][:10]}", "markdown": md,
            "generator": generator, "facts": facts}
