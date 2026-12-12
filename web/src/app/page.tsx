"use client";

import { useEffect, useState } from "react";
import { Activity, Cpu, Database, GitFork, Inbox, MessageSquareCode, RefreshCw } from "lucide-react";
import GraphExplorer from "@/components/GraphExplorer";
import IngestionHITL from "@/components/IngestionHITL";
import SplitPaneQA from "@/components/SplitPaneQA";
import TelemetryDashboard from "@/components/TelemetryDashboard";
import { fetchRuntimeStatus, RuntimeStatusDTO } from "@/lib/api";

type ScreenKey = "explorer" | "qa" | "hitl" | "telemetry";

const SCREENS: Array<{ key: ScreenKey; label: string; subtitle: string; icon: typeof GitFork }> = [
  {
    key: "explorer",
    label: "Graph Explorer",
    subtitle: "Sigma.js WebGL Multi-Domain Lineage",
    icon: GitFork,
  },
  {
    key: "qa",
    label: "Split-Pane Q&A",
    subtitle: "Bridge-Aware vs. Vector RAG",
    icon: MessageSquareCode,
  },
  {
    key: "hitl",
    label: "Ingestion & HITL",
    subtitle: "Redis Streams & Checkpoint Queue",
    icon: Inbox,
  },
  {
    key: "telemetry",
    label: "Telemetry & Ablations",
    subtitle: "Live Metrics & 5-Track Matrix",
    icon: Activity,
  },
];

export default function EvoGraphWorkspace() {
  const [active, setActive] = useState<ScreenKey>("explorer");
  const [prefilledQuestion, setPrefilledQuestion] = useState<string>("");
  const [status, setStatus] = useState<RuntimeStatusDTO | null>(null);

  const loadStatus = async () => {
    try {
      const s = await fetchRuntimeStatus();
      setStatus(s);
    } catch {
      setStatus(null);
    }
  };

  useEffect(() => {
    void loadStatus();
  }, [active]);

  const handleAskLineage = (question: string) => {
    setPrefilledQuestion(question);
    setActive("qa");
  };

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <h1>EvoGraph</h1>
          <span>Research-Evolution GraphRAG</span>
        </div>

        <nav className="nav-list">
          {SCREENS.map((screen) => {
            const Icon = screen.icon;
            return (
              <button
                key={screen.key}
                className={`nav-btn ${active === screen.key ? "active" : ""}`}
                onClick={() => setActive(screen.key)}
              >
                <Icon size={17} />
                <div>
                  <div>{screen.label}</div>
                  <div style={{ fontSize: "0.7rem", color: "var(--muted)" }}>
                    {screen.subtitle}
                  </div>
                </div>
              </button>
            );
          })}
        </nav>

        <div
          style={{
            marginTop: "auto",
            borderTop: "1px solid var(--border)",
            paddingTop: 12,
            fontSize: "0.74rem",
            color: "var(--muted)",
            lineHeight: 1.5,
          }}
        >
          <div>Domains: MI · GraphML · Causal AI</div>
          <div>Cascade: Qwen3-4B / 30B-A3B MoE</div>
        </div>
      </aside>

      <main className="main-area" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
        {/* Live System Runtime Status Bar */}
        <div
          className="card"
          style={{
            padding: "8px 14px",
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            gap: 8,
            fontSize: "0.76rem",
          }}
        >
          <span
            className={`badge ${status ? "badge-gml" : "badge-bridge"}`}
            style={{ display: "inline-flex", alignItems: "center", gap: 5 }}
          >
            <Database size={12} />
            {status
              ? status.store_mode === "live_neo4j_redis_postgres"
                ? "Live Neo4j + Redis + Postgres"
                : "Seeded In-Memory Graph"
              : "API Offline (:8000)"}
          </span>

          {status && (
            <>
              <span
                className="badge badge-mi"
                style={{ display: "inline-flex", alignItems: "center", gap: 5 }}
              >
                <Cpu size={12} /> {status.synthesizer_mode}
              </span>
              <span className="badge">{status.embedder_mode}</span>
              <span className="badge badge-cai">
                {status.node_count} nodes · {status.edge_count} edges · {status.chunk_count} PDF
                chunks · {status.claim_count} claims
              </span>
            </>
          )}

          <button
            className="btn btn-secondary"
            style={{ marginLeft: "auto", padding: "4px 8px", fontSize: "0.72rem" }}
            onClick={() => void loadStatus()}
            title="Refresh live runtime status"
          >
            <RefreshCw size={12} /> Status
          </button>
        </div>

        {active === "explorer" && <GraphExplorer onAskLineage={handleAskLineage} />}
        {active === "qa" && <SplitPaneQA prefilledQuery={prefilledQuestion} />}
        {active === "hitl" && <IngestionHITL onGraphUpdated={() => void loadStatus()} />}
        {active === "telemetry" && <TelemetryDashboard />}
      </main>
    </div>
  );
}
