import { useState } from "react";
import { useApi } from "../api";
import type { Any } from "../api";
import { Card, ErrorBox, Loading, Provenance, RiskBadge } from "../components/ui";
import GlobeMap, { DEFAULT_LAYERS, type Layers } from "../components/GlobeMap";

export default function RiskMap() {
  const map = useApi("/api/risk/map");
  const ctry = useApi("/api/risk/countries");
  const [layers, setLayers] = useState<Layers>({ ...DEFAULT_LAYERS, ports: true });
  const [q, setQ] = useState("");
  const [region, setRegion] = useState("");
  if (map.error) return <ErrorBox error={map.error} onRetry={map.reload} />;
  const regions = ctry.data ? [...new Set((ctry.data as Any[]).map((c) => c.region))].sort() : [];
  const rows = (ctry.data ?? []).filter((c: Any) => (!q || c.name.toLowerCase().includes(q.toLowerCase()) || c.iso3 === q.toUpperCase()) && (!region || c.region === region));
  return (
    <>
      <div className="top">
        <div><h1>Global Supply Chain Risk Map</h1>
          <p>Country shading = composite risk index from real World Bank data. Markers = the synthetic enterprise network on real
            UN/LOCODE coordinates; lanes routed through real major ports and maritime chokepoints.</p></div>
        <div className="top-r"><Provenance kind="mixed" /></div>
      </div>
      <div className="filters">
        {(Object.keys(layers) as (keyof Layers)[]).map((k) => (
          <button key={k} className={`chip ${layers[k] ? "on" : ""}`} onClick={() => setLayers({ ...layers, [k]: !layers[k] })}>{layers[k] ? "✓ " : ""}{k}</button>))}
      </div>
      <Card>{map.data && ctry.data ? <GlobeMap map={map.data} countries={ctry.data} layers={layers} height={620} /> : <Loading what="Rendering map" />}</Card>
      <Card title="Country risk index" subtitle="Components are percentile ranks (0 = best, 1 = worst). Scores need ≥70% indicator coverage." className="mt">
        <div className="filters" style={{ marginTop: 8 }}>
          <input placeholder="Search country / ISO3" value={q} onChange={(e) => setQ(e.target.value)} />
          <select value={region} onChange={(e) => setRegion(e.target.value)}><option value="">All regions</option>{regions.map((r) => <option key={r}>{r}</option>)}</select>
          <span className="tiny">{rows.length} countries</span>
        </div>
        <div className="scroll"><table className="t"><thead><tr><th>Country</th><th>Region</th><th>Risk index</th><th className="n">LPI</th><th className="n">Pol. stability</th>
          <th className="n">Inflation %</th><th className="n">GDP growth %</th><th className="n">Logistics</th><th className="n">Political</th><th className="n">Macro</th><th className="n">Live</th></tr></thead>
          <tbody>{rows.map((c: Any) => (
            <tr key={c.iso3}><td><b>{c.name}</b> <span className="tiny">{c.iso3}</span></td><td className="muted">{c.region}</td><td><RiskBadge score={c.risk_score} /></td>
              <td className="n">{c.lpi?.toFixed(2) ?? "–"} <span className="tiny">{c.lpi_year ?? ""}</span></td><td className="n">{c.pol_stab?.toFixed(2) ?? "–"}</td>
              <td className="n">{c.inflation?.toFixed(1) ?? "–"}</td><td className="n">{c.gdp_growth?.toFixed(1) ?? "–"}</td>
              <td className="n">{c.logistics?.toFixed(2) ?? "–"}</td><td className="n">{c.political?.toFixed(2) ?? "–"}</td><td className="n">{c.macro?.toFixed(2) ?? "–"}</td><td className="n">{c.live?.toFixed(2) ?? "–"}</td></tr>))}
          </tbody></table></div>
      </Card>
    </>
  );
}
