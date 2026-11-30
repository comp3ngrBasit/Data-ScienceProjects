import { useState } from "react";
import { api, useApi } from "../api";
import type { Any } from "../api";
import { Card, ErrorBox, Loading, Provenance } from "../components/ui";
import { STATUS } from "../theme";

const SOURCES: [string, string, string][] = [
  ["worldbank", "World Bank Open Data API", "LPI, WGI political stability, inflation, GDP growth, trade % GDP"],
  ["comtrade", "UN Comtrade", "Bilateral imports by HS chapter (preview API without key)"],
  ["noaa", "NOAA / NWS alerts", "Active hurricane, flood, winter-storm… alerts → weather risk signals"],
  ["gdelt", "GDELT DOC 2.0", "Last 7 days of supply-chain risk news → NLP risk signals"],
  ["ports", "UN/LOCODE", "Port locations (shipped snapshot)"],
  ["dataco", "DataCo (Kaggle)", "Order-line history 2015–2018"],
];

export default function DataOps() {
  const runs = useApi("/api/ingestion/runs?limit=60");
  const prov = useApi("/api/data/provenance");
  const [msg, setMsg] = useState<string | null>(null);
  const trigger = (s: string) => api(`/api/ingest/${s}`, { params: {} }).then(() => { setMsg(`Ingestion of ${s} started in the background – refresh runs in a few seconds.`); setTimeout(runs.reload, 4000); })
    .catch((e) => setMsg(e.message));
  return (
    <>
      <div className="top"><div><h1>Data Sources & Pipelines</h1>
        <p>Every ingestion run is logged with status and error. Live sources never write placeholder data: if an API is unreachable the run is
          marked failed and the last real snapshot stays in use.</p></div></div>
      {msg && <div className="callout" style={{ marginBottom: 12 }}>{msg}</div>}
      <div className="grid g2">
        <Card title="Trigger ingestion">
          <table className="t"><tbody>{SOURCES.map(([k, n, d]) => (
            <tr key={k}><td><b>{n}</b><div className="tiny">{d}</div></td><td style={{ width: 90 }}><button className="btn" onClick={() => trigger(k)}>Run</button></td></tr>))}</tbody></table>
        </Card>
        <Card title="Ingestion runs">
          {runs.error ? <ErrorBox error={runs.error} /> : !runs.data ? <Loading /> : (
            <div className="scroll" style={{ maxHeight: 380 }}><table className="t"><thead><tr><th>#</th><th>Source</th><th>Status</th><th className="n">Rows</th><th>Finished</th><th>Error</th></tr></thead><tbody>
              {runs.data.map((r: Any) => <tr key={r.id}><td>{r.id}</td><td>{r.source}</td>
                <td style={{ color: r.status === "success" ? STATUS.good : r.status === "failed" ? STATUS.critical : STATUS.warning }}>{r.status === "success" ? "✓" : r.status === "failed" ? "✕" : "!"} {r.status}</td>
                <td className="n">{r.rows?.toLocaleString()}</td><td className="muted">{String(r.finished_at).slice(0, 16)}</td><td className="tiny" title={r.error ?? ""}>{r.error ? String(r.error).slice(0, 80) : ""}</td></tr>)}
            </tbody></table></div>)}
        </Card>
      </div>
      <Card title="Provenance of shipped real data" subtitle="SHA-256 recorded at download; files in data/raw are never modified" className="mt">
        {!prov.data ? <Loading /> : (<>
          <table className="t"><thead><tr><th>Dataset</th><th>File</th><th>Source last updated</th><th>Retrieved</th><th>SHA-256</th><th></th></tr></thead><tbody>
            {prov.data.real_files.files.map((f: Any) => <tr key={f.path}><td>{f.dataset}<div className="tiny">{f.note}</div></td><td className="mono">{f.path}</td>
              <td>{f.source_last_updated ?? "–"}</td><td>{f.retrieved_on}</td><td className="mono tiny">{f.sha256.slice(0, 16)}…</td><td><Provenance kind="real" /></td></tr>)}
          </tbody></table>
          <h4 style={{ fontSize: 13, margin: "16px 0 6px" }}>Synthetic components <Provenance kind="synthetic" /></h4>
          <ul className="small">{Object.entries(prov.data.synthetic).map(([k, v]) => <li key={k}><b>{k}</b>: {String(v)}</li>)}</ul>
        </>)}
      </Card>
    </>
  );
}
