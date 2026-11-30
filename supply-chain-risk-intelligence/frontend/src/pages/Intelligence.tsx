import { useState } from "react";
import { marked } from "marked";
import { api, useApi } from "../api";
import type { Any } from "../api";
import { Card, Empty, ErrorBox, Loading, Provenance } from "../components/ui";
import { Plot } from "../components/Plot";
import { SERIES } from "../theme";

const SAMPLE = `Typhoon forces closure of Kaohsiung container terminals
Dockworkers at Rotterdam announce 48-hour strike
Strike called off at Felixstowe after pay deal reached
New museum opens in Singapore`;

export default function Intelligence() {
  const sig = useApi("/api/signals?limit=300");
  const reports = useApi("/api/reports?limit=10");
  const [text, setText] = useState(SAMPLE);
  const [ext, setExt] = useState<Any>(null);
  const [rep, setRep] = useState<Any>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const extract = () => api("/api/nlp/extract", { texts: text.split("\n").filter((t) => t.trim()) }).then(setExt).catch((e) => setErr(e.message));
  const gen = () => { setBusy(true); api("/api/reports/executive", { use_llm: true }).then((r) => { setRep(r); reports.reload(); }).catch((e) => setErr(e.message)).finally(() => setBusy(false)); };
  const shown = rep ?? reports.data?.[0];
  const cats = sig.data ? Object.entries((sig.data as Any[]).reduce((a: Any, s: Any) => ({ ...a, [s.category]: (a[s.category] ?? 0) + 1 }), {})) : [];
  return (
    <>
      <div className="top"><div><h1>Risk Intelligence & Executive Reports</h1>
        <p>NLP extracts structured geopolitical, weather, economic, labor, industrial, cyber and logistics risks from GDELT news and
          NOAA alerts. The executive brief is assembled from live platform outputs; an LLM (if configured) only rewrites the prose.</p></div>
        <div className="top-r"><Provenance kind="real" /></div></div>
      {err && <ErrorBox error={err} />}
      <div className="grid g-2-1">
        <Card title="Executive intelligence brief" right={<button className="btn primary" disabled={busy} onClick={gen}>{busy ? "Generating…" : "Generate new brief"}</button>}
          subtitle={shown ? `${shown.title} · generator: ${shown.generator}` : "No brief yet"}>
          {shown ? <div className="md" dangerouslySetInnerHTML={{ __html: marked.parse(shown.markdown) as string }} /> : <Empty>Generate the first brief.</Empty>}
        </Card>
        <div className="grid" style={{ alignContent: "start" }}>
          <Card title="NLP risk extractor" subtitle="One headline per line (rules extractor; LLM when SCRIP_ANTHROPIC_API_KEY is set)">
            <textarea rows={6} value={text} onChange={(e) => setText(e.target.value)} />
            <div className="row" style={{ marginTop: 8 }}><button className="btn" onClick={extract}>Extract risks</button></div>
            {ext && <div className="list" style={{ marginTop: 10 }}>{ext.map((e: Any, i: number) => (
              <div className="item" key={i}><div className="small"><b>{e.text}</b></div>
                {e.risks.length ? e.risks.map((r: Any, j: number) => (
                  <div className="tiny" key={j} style={{ color: "#cfcfcf" }}>→ <b>{r.category}</b> · severity {r.severity.toFixed(2)} · confidence {r.confidence.toFixed(2)}
                    {r.iso3 ? ` · ${r.iso3}` : ""}{r.port_locode ? ` · port ${r.port_locode}` : ""}{r.chokepoint ? ` · ${r.chokepoint}` : ""} <span className="muted">[{r.evidence}]</span></div>))
                  : <div className="tiny">no supply-chain risk detected</div>}</div>))}</div>}
          </Card>
          <Card title="Past briefs">
            {reports.data?.length ? <table className="t"><tbody>{reports.data.map((r: Any) => (
              <tr key={r.id} style={{ cursor: "pointer" }} onClick={() => setRep(r)}><td>#{r.id}</td><td>{r.title}</td><td className="muted">{r.generator}</td></tr>))}</tbody></table>
              : <p className="muted small">None yet.</p>}
          </Card>
        </div>
      </div>
      <Card title="Live risk signal feed" subtitle="Extracted from real GDELT articles and NOAA alerts" className="mt">
        {sig.error ? <ErrorBox error={sig.error} /> : !sig.data ? <Loading /> : !sig.data.length ? (
          <Empty>No live signals yet. Run <span className="mono">python -m scrip.pipelines.cli ingest --source gdelt</span> (and <span className="mono">noaa</span>) on a networked host,
            or use Data & Pipelines → Trigger ingestion. Nothing is shown until real articles have been fetched.</Empty>) : (
          <div className="grid g-1-2">
            <Plot height={240} data={[{ type: "bar", x: cats.map((c) => c[0]), y: cats.map((c) => c[1]), marker: { color: SERIES[0] } }]} />
            <div className="scroll" style={{ maxHeight: 300 }}><table className="t"><thead><tr><th>When</th><th>Category</th><th>Country</th><th className="n">Severity</th><th>Text</th></tr></thead><tbody>
              {sig.data.map((s: Any) => <tr key={s.id}><td className="muted">{String(s.published_at).slice(0, 16)}</td><td>{s.category}</td><td>{s.iso3 ?? "–"}</td>
                <td className="n">{s.severity.toFixed(2)}</td><td className="small">{s.source_kind === "news" ? <a href={s.source_ref} target="_blank" rel="noreferrer">{s.text}</a> : s.text}</td></tr>)}
            </tbody></table></div></div>)}
      </Card>
    </>
  );
}
