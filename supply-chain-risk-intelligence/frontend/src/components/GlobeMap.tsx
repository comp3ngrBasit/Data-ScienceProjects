import { Plot } from "./Plot";
import type { Any } from "../api";
import { usd, pct } from "../api";
import { SERIES, SEQ_RISK, STATUS } from "../theme";

export type Layers = { countries: boolean; lanes: boolean; suppliers: boolean; facilities: boolean; ports: boolean; signals: boolean };
export const DEFAULT_LAYERS: Layers = { countries: true, lanes: true, suppliers: true, facilities: true, ports: false, signals: true };

const lineTrace = (edges: Any[], name: string, color: string, width: number, opacity: number): Any => {
  const lat: (number | null)[] = [], lon: (number | null)[] = [];
  edges.forEach((e) => { lat.push(e.src_lat, e.dst_lat, null); lon.push(e.src_lon, e.dst_lon, null); });
  return { type: "scattergeo", mode: "lines", lat, lon, name, hoverinfo: "skip", line: { color, width }, opacity };
};

export default function GlobeMap({ map, countries, layers = DEFAULT_LAYERS, height = 520 }:
  { map: Any; countries?: Any[]; layers?: Layers; height?: number }) {
  const traces: Any[] = [];
  if (layers.countries && countries) {
    const c = countries.filter((x: Any) => x.risk_score != null);
    traces.push({
      type: "choropleth", locations: c.map((x: Any) => x.iso3), z: c.map((x: Any) => x.risk_score), zmin: 0, zmax: 100,
      colorscale: SEQ_RISK, marker: { line: { color: "#0e1116", width: 0.4 }, opacity: 0.8 }, name: "Country risk index",
      colorbar: { title: { text: "Country risk", side: "right", font: { size: 11 } }, thickness: 8, len: 0.5, x: 1.0, tickfont: { size: 10 } },
      text: c.map((x: Any) => `<b>${x.name}</b><br>Risk index ${x.risk_score?.toFixed(0)}/100<br>LPI ${x.lpi?.toFixed(2) ?? "n/a"} · Pol. stability ${x.pol_stab?.toFixed(2) ?? "n/a"}`),
      hovertemplate: "%{text}<extra></extra>",
    });
  }
  if (layers.lanes) {
    const e = map.edges as Any[];
    traces.push(lineTrace(e.filter((x) => x.src_id.startsWith("S2")), "Tier-2 → Tier-1", "#6b7280", 0.6, 0.45));
    traces.push(lineTrace(e.filter((x) => x.src_id.startsWith("S1")), "Tier-1 → Plant", "#7d8aa3", 0.8, 0.5));
    traces.push(lineTrace(e.filter((x) => x.src_id.startsWith("P")), "Plant → DC", SERIES[2], 1.1, 0.6));
  }
  if (layers.ports) {
    const p = map.ports as Any[];
    traces.push({ type: "scattergeo", mode: "markers", lat: p.map((x) => x.lat), lon: p.map((x) => x.lon), name: "Major ports",
      marker: { symbol: "square", size: 5, color: "#9c9c9c", line: { width: 0 } }, text: p.map((x) => `${x.name} (${x.locode})`),
      hovertemplate: "⚓ %{text}<extra></extra>" });
  }
  if (layers.suppliers) {
    const s = map.suppliers as Any[];
    const maxEl = Math.max(...s.map((x) => x.expected_loss || 0), 1);
    [2, 1].forEach((tier, i) => {
      const ss = s.filter((x) => x.tier === tier);
      traces.push({ type: "scattergeo", mode: "markers", name: `Tier-${tier} suppliers (synthetic)`,
        lat: ss.map((x) => x.lat), lon: ss.map((x) => x.lon), customdata: ss.map((x) => x.id),
        marker: { size: ss.map((x) => 8 + 22 * Math.sqrt((x.expected_loss || 0) / maxEl)), color: i === 0 ? SERIES[3] : SERIES[0],
          line: { color: "#161a21", width: 2 }, opacity: 0.92 },
        text: ss.map((x) => `<b>${x.name}</b> · ${x.city}, ${x.iso3}<br>${x.commodity}${x.single_source ? " · single-sourced" : ""}<br>P(disruption 90d) ${pct(x.p90)} · effective outage ${pct(x.p_effective_outage)}<br>Expected loss ${usd(x.expected_loss)}`),
        hovertemplate: "%{text}<extra></extra>" });
    });
  }
  if (layers.facilities) {
    const f = map.facilities as Any[];
    traces.push({ type: "scattergeo", mode: "markers+text", name: "Plants & DCs (synthetic)", lat: f.map((x) => x.lat), lon: f.map((x) => x.lon),
      customdata: f.map((x) => x.id), text: f.map((x) => x.id), textposition: "top center", textfont: { size: 9, color: "#cfcfcf" },
      marker: { symbol: f.map((x) => (x.kind === "dc" ? "diamond" : "triangle-up")), size: 11, color: f.map((x) => (x.kind === "dc" ? SERIES[2] : SERIES[4])),
        line: { color: "#161a21", width: 2 } },
      hovertext: f.map((x) => `<b>${x.name}</b> (${x.kind.toUpperCase()})<br>${x.city}, ${x.iso3}<br>P(${x.kind === "dc" ? "stock-out" : "shortage"} 90d) ${pct(x.p_shortage)}`),
      hovertemplate: "%{hovertext}<extra></extra>" });
  }
  if (layers.signals && map.signals?.length) {
    const g = map.signals as Any[];
    traces.push({ type: "scattergeo", mode: "markers", name: "Live risk signals", lat: g.map((x) => x.lat), lon: g.map((x) => x.lon),
      marker: { symbol: "circle-open", size: g.map((x) => 10 + 14 * x.severity), color: STATUS.critical, line: { width: 2 } },
      text: g.map((x) => `[${x.category}] ${x.text}`), hovertemplate: "%{text}<extra></extra>" });
  }
  if (layers.signals && map.weather_alerts?.length) {
    const w = map.weather_alerts as Any[];
    traces.push({ type: "scattergeo", mode: "markers", name: "NOAA alerts", lat: w.map((x) => x.lat), lon: w.map((x) => x.lon),
      marker: { symbol: "star", size: 9, color: STATUS.warning }, text: w.map((x) => `${x.event}: ${x.headline ?? ""}`),
      hovertemplate: "%{text}<extra></extra>" });
  }
  return (
    <div>
      <Plot modebar height={height} data={traces} layout={{
        margin: { l: 0, r: 0, t: 0, b: 0 }, showlegend: true, legend: { orientation: "h", y: -0.02, x: 0, font: { size: 11 } },
        geo: { projection: { type: "natural earth" }, showframe: false, showcoastlines: true, coastlinecolor: "#3a4150",
          showland: true, landcolor: "#1b2029", showocean: true, oceancolor: "#0e1116", showcountries: true, countrycolor: "#2a303b",
          bgcolor: "rgba(0,0,0,0)", lataxis: { range: [-50, 75] } },
      }} />
    </div>
  );
}
