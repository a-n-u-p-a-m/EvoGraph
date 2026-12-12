"use client";

import { useState } from "react";
import { Activity, GitFork, Inbox, MessageSquareCode } from "lucide-react";
import GraphExplorer from "@/components/GraphExplorer";
import IngestionHITL from "@/components/IngestionHITL";
import SplitPaneQA from "@/components/SplitPaneQA";
import TelemetryDashboard from "@/components/TelemetryDashboard";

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

      <main className="main-area">
        {active === "explorer" && <GraphExplorer />}
        {active === "qa" && <SplitPaneQA />}
        {active === "hitl" && <IngestionHITL />}
        {active === "telemetry" && <TelemetryDashboard />}
      </main>
    </div>
  );
}
