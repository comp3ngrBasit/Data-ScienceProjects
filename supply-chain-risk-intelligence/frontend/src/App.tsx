import { useEffect, useState } from "react";
import { useApi } from "./api";
import CommandCenter from "./pages/CommandCenter";
import RiskMap from "./pages/RiskMap";
import Suppliers from "./pages/Suppliers";
import Shipments from "./pages/Shipments";
import Demand from "./pages/Demand";
import Exposure from "./pages/Exposure";
import Scenarios from "./pages/Scenarios";
import Recommendations from "./pages/Recommendations";
import Intelligence from "./pages/Intelligence";
import Models from "./pages/Models";
import DataOps from "./pages/DataOps";

const PAGES = [
  { sec: "Monitor" },
  { id: "command", label: "Command Center", ico: "◎", el: CommandCenter },
  { id: "map", label: "Global Risk Map", ico: "◍", el: RiskMap },
  { id: "suppliers", label: "Supplier Vulnerability", ico: "▤", el: Suppliers },
  { id: "shipments", label: "Shipment Delays", ico: "⇢", el: Shipments },
  { id: "demand", label: "Demand Forecast", ico: "∿", el: Demand },
  { sec: "Decide" },
  { id: "exposure", label: "Financial Exposure", ico: "$", el: Exposure },
  { id: "scenarios", label: "What-if Simulation", ico: "⟳", el: Scenarios },
  { id: "recs", label: "Mitigation & Routing", ico: "✦", el: Recommendations },
  { id: "intel", label: "Intelligence & Reports", ico: "☰", el: Intelligence },
  { sec: "Trust" },
  { id: "models", label: "Models & Explainability", ico: "◈", el: Models },
  { id: "data", label: "Data & Pipelines", ico: "⛁", el: DataOps },
] as const;

type PageId = Extract<(typeof PAGES)[number], { id: string }>["id"];

export default function App() {
  const initial = (location.hash.slice(1) || "command") as PageId;
  const [page, setPage] = useState<PageId>(initial);
  const health = useApi("/api/health");
  useEffect(() => {
    const on = () => setPage((location.hash.slice(1) || "command") as PageId);
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  const go = (id: PageId) => { location.hash = id; setPage(id); window.scrollTo(0, 0); };
  const cur = PAGES.find((p) => "id" in p && p.id === page) as Extract<(typeof PAGES)[number], { id: string }> | undefined;
  const Page = (cur ?? PAGES[1]).el;
  return (
    <div className="shell">
      <nav className="nav" aria-label="Main">
        <div className="brand"><div className="brand-mark">S</div><div><b>SCRIP</b><span>Supply Chain Risk Intelligence</span></div></div>
        {PAGES.map((p, i) => "sec" in p ? <div key={i} className="nav-sec">{p.sec}</div> : (
          <button key={p.id} className={page === p.id ? "on" : ""} onClick={() => go(p.id)}>
            <span className="ico">{p.ico}</span>{p.label}
          </button>
        ))}
        <div className="nav-foot">
          {health.data ? <>API {health.data.version} · {health.data.database}<br />{health.data.models.length} models registered
            {health.data.llm_enabled ? " · LLM on" : ""}</> : health.error ? <span style={{ color: "#ff9a9a" }}>API unreachable</span> : "Connecting…"}
        </div>
      </nav>
      <main className="main"><Page go={go as (id: string) => void} /></main>
    </div>
  );
}
