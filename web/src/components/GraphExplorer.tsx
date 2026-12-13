"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import Graph from "graphology";
import {
  AlertTriangle,
  Compass,
  GitBranch,
  Layers,
  MessageSquareCode,
  RefreshCw,
  RotateCcw,
  Search,
} from "lucide-react";
import {
  ArticulationImpactDTO,
  CommunitySummaryDTO,
  fetchArticulationImpact,
  fetchCommunities,
  fetchGraph,
  fetchShortestPath,
  GraphEdgeDTO,
  GraphNodeDTO,
  GraphResponseDTO,
  ShortestPathResponseDTO,
} from "@/lib/api";

const COMPONENT_PALETTE = ["#38bdf8", "#fbbf24", "#a78bfa", "#34d399", "#f472b6", "#fb923c"];

const DOMAIN_COLORS: Record<string, string> = {
  mechanistic_interpretability: "#38bdf8",
  graph_ml: "#34d399",
  causal_ai: "#fbbf24",
  cross_domain: "#a78bfa",
};

const DOMAIN_CENTERS: Record<string, [number, number]> = {
  mechanistic_interpretability: [-1.4, 0.85],
  graph_ml: [1.4, 0.85],
  causal_ai: [0.0, -1.15],
  cross_domain: [0.0, 0.0],
};

const ALL_RELATION_TYPES = [
  "EXTENDS_METHOD",
  "REFUTES_CLAIM",
  "ADAPTS_THEORY_FROM",
  "BRIDGES_TO",
  "USES_METHOD",
  "EVALUATES_ON",
] as const;

const RELATION_VERBS: Record<string, string> = {
  EXTENDS_METHOD: "builds upon",
  REFUTES_CLAIM: "refutes",
  ADAPTS_THEORY_FROM: "adapts theory from",
  BRIDGES_TO: "bridges to",
  USES_METHOD: "uses",
  EVALUATES_ON: "evaluates on",
};

export default function GraphExplorer({
  onAskLineage,
}: {
  onAskLineage?: (question: string) => void;
}) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [data, setData] = useState<GraphResponseDTO | null>(null);
  const [domainFilter, setDomainFilter] = useState<string>("all");
  const [maxYear, setMaxYear] = useState<number>(2026);
  const [activeRelations, setActiveRelations] = useState<string[]>([...ALL_RELATION_TYPES]);
  const [layoutMode, setLayoutMode] = useState<"triangle" | "radial">("triangle");
  const [searchTerm, setSearchTerm] = useState("");
  const [selectedNode, setSelectedNode] = useState<GraphNodeDTO | null>(null);
  const [pathSource, setPathSource] = useState<string>("activation_patching");
  const [pathTarget, setPathTarget] = useState<string>("do_calculus");
  const [shortestPath, setShortestPath] = useState<ShortestPathResponseDTO | null>(null);
  const [communities, setCommunities] = useState<CommunitySummaryDTO[]>([]);
  const [highlightedCommunityId, setHighlightedCommunityId] = useState<number | null>(null);
  const [removedImpact, setRemovedImpact] = useState<ArticulationImpactDTO | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const load = async (domain: string, yearLimit: number) => {
    setLoading(true);
    setError(null);
    try {
      const [resp, commResp] = await Promise.all([
        fetchGraph(domain, 1990, yearLimit),
        fetchCommunities().catch(() => ({ count: 0, communities: [] })),
      ]);
      setData(resp);
      setCommunities(commResp.communities);
      setSelectedNode(
        (prev) =>
          (prev && resp.nodes.find((n) => n.id === prev.id)) ??
          resp.nodes.find((n) => n.is_articulation) ??
          resp.nodes[0] ??
          null,
      );
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load(domainFilter, maxYear);
  }, [domainFilter, maxYear]);

  const toggleRelation = (rel: string) => {
    setActiveRelations((prev) =>
      prev.includes(rel) ? prev.filter((r) => r !== rel) : [...prev, rel],
    );
  };

  const handleFindPath = async () => {
    if (!pathSource || !pathTarget) return;
    setError(null);
    setRemovedImpact(null);
    try {
      const res = await fetchShortestPath(pathSource, pathTarget);
      setShortestPath(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleSimulateRemoval = async (nodeId: string) => {
    setError(null);
    setShortestPath(null);
    try {
      const impact = await fetchArticulationImpact(nodeId);
      setRemovedImpact(impact);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const filteredEdges: GraphEdgeDTO[] = useMemo(() => {
    if (!data) return [];
    const relSet = new Set(activeRelations);
    return data.edges.filter((e) => relSet.has(e.relation_type));
  }, [data, activeRelations]);

  const incidentEdges: GraphEdgeDTO[] = useMemo(() => {
    if (!selectedNode) return [];
    return filteredEdges.filter(
      (e) => e.source_id === selectedNode.id || e.target_id === selectedNode.id,
    );
  }, [filteredEdges, selectedNode]);

  const pathNodeSet = useMemo(
    () => new Set(shortestPath?.found ? shortestPath.node_ids : []),
    [shortestPath],
  );
  const pathEdgeSet = useMemo(
    () => new Set(shortestPath?.found ? shortestPath.edges.map((e) => e.id) : []),
    [shortestPath],
  );
  const highlightedCommMembers = useMemo(() => {
    if (highlightedCommunityId === null) return null;
    const comm = communities.find((c) => c.community_id === highlightedCommunityId);
    return comm ? new Set(comm.member_ids) : null;
  }, [communities, highlightedCommunityId]);

  const severedEdgeSet = useMemo(
    () => new Set(removedImpact?.severed_edge_ids ?? []),
    [removedImpact],
  );
  const impactComponentColorByNode = useMemo(() => {
    const m = new Map<string, string>();
    if (!removedImpact) return m;
    removedImpact.component_groups.forEach((group, idx) => {
      const col = COMPONENT_PALETTE[idx % COMPONENT_PALETTE.length];
      group.forEach((nid) => m.set(nid, col));
    });
    return m;
  }, [removedImpact]);

  const nodeNameById = useMemo(() => {
    const m = new Map<string, string>();
    data?.nodes.forEach((n) => m.set(n.id, n.name));
    return m;
  }, [data]);

  useEffect(() => {
    if (!data || !containerRef.current) return;
    let renderer: { kill: () => void } | null = null;
    let cancelled = false;

    const mountSigma = async () => {
      const { default: Sigma } = await import("sigma");
      if (cancelled || !containerRef.current) return;

      const graph = new Graph({ multi: true, type: "directed" });
      const perDomainIndex: Record<string, number> = {};
      const q = searchTerm.trim().toLowerCase();
      const totalNodes = Math.max(data.nodes.length, 1);

      data.nodes.forEach((node, globalIdx) => {
        const idx = perDomainIndex[node.domain] ?? 0;
        perDomainIndex[node.domain] = idx + 1;

        let x = 0;
        let y = 0;
        if (layoutMode === "triangle") {
          const [cx, cy] = DOMAIN_CENTERS[node.domain] ?? [0, 0];
          const angle = (idx * 2.399963) % (2 * Math.PI);
          const radius = node.is_articulation ? 0.25 : 0.45 + 0.14 * Math.sqrt(idx + 1);
          x = cx + Math.cos(angle) * radius;
          y = cy + Math.sin(angle) * radius;
        } else {
          // Radial force-inspired concentric layout: articulation hubs inner ring, domain arcs outer ring.
          const angle = (globalIdx / totalNodes) * 2 * Math.PI;
          const ringRadius = node.is_articulation ? 0.55 : 1.55 + ((idx % 3) * 0.22);
          x = Math.cos(angle) * ringRadius;
          y = Math.sin(angle) * ringRadius;
        }

        const isRemoved = removedImpact?.node_id === node.id;
        const impactColor = impactComponentColorByNode.get(node.id);
        const inPath = pathNodeSet.has(node.id);
        const matchesSearch =
          !q || node.name.toLowerCase().includes(q) || node.id.toLowerCase().includes(q);
        const matchesComm = !highlightedCommMembers || highlightedCommMembers.has(node.id);
        const isHighlighted = matchesSearch && matchesComm;

        graph.addNode(node.id, {
          x,
          y,
          size: isRemoved ? 6 : inPath ? 16 : node.is_articulation ? 13 : 8,
          label: isRemoved
            ? `✕ ${node.name} (removed)`
            : inPath
              ? `★ ${node.name}`
              : node.is_articulation
                ? `◆ ${node.name}`
                : node.name,
          color: isRemoved
            ? "#334155"
            : impactColor
              ? impactColor
              : inPath
                ? "#facc15"
                : isHighlighted
                  ? node.is_articulation
                    ? "#f43f5e"
                    : (DOMAIN_COLORS[node.domain] ?? "#94a3b8")
                  : "#1e293b",
        });
      });

      filteredEdges.forEach((edge) => {
        if (!graph.hasNode(edge.source_id) || !graph.hasNode(edge.target_id)) return;
        const isSevered = severedEdgeSet.has(edge.id);
        const onPath = pathEdgeSet.has(edge.id);
        const color = isSevered
          ? "#ef4444"
          : onPath
            ? "#facc15"
            : edge.is_bridge || edge.is_cross_domain
              ? "#f43f5e"
              : edge.relation_type === "REFUTES_CLAIM"
                ? "#fb923c"
                : "#475569";
        graph.addEdgeWithKey(edge.id, edge.source_id, edge.target_id, {
          label: isSevered ? "✕ SEVERED" : (RELATION_VERBS[edge.relation_type] ?? edge.relation_type),
          size: isSevered ? 3.8 : onPath ? 4.5 : edge.is_bridge || edge.is_cross_domain ? 2.8 : 1.4,
          color,
        });
      });

      const sigmaInstance = new Sigma(graph, containerRef.current, {
        renderLabels: true,
        labelColor: { color: "#e6edf7" },
        labelSize: 12,
        defaultEdgeType: "arrow",
      });

      sigmaInstance.on("clickNode", ({ node }) => {
        const found = data.nodes.find((n) => n.id === node);
        if (found) setSelectedNode(found);
      });

      renderer = sigmaInstance;
    };

    void mountSigma();

    return () => {
      cancelled = true;
      if (renderer) renderer.kill();
    };
  }, [
    data,
    filteredEdges,
    searchTerm,
    layoutMode,
    pathNodeSet,
    pathEdgeSet,
    highlightedCommMembers,
    removedImpact,
    severedEdgeSet,
    impactComponentColorByNode,
  ]);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <div className="stat-grid">
        <div className="stat-box">
          <div className="stat-label">Entities (≤ {maxYear})</div>
          <div className="stat-val">{data?.stats.node_count ?? "—"}</div>
        </div>
        <div className="stat-box">
          <div className="stat-label">Visible Lineages</div>
          <div className="stat-val">{filteredEdges.length}</div>
        </div>
        <div className="stat-box">
          <div className="stat-label">Articulation Hubs</div>
          <div className="stat-val" style={{ color: "#f43f5e" }}>
            {data?.stats.articulation_count ?? "—"}
          </div>
        </div>
        <div className="stat-box">
          <div className="stat-label">Research Communities</div>
          <div className="stat-val" style={{ color: "#38bdf8" }}>
            {communities.length || "—"}
          </div>
        </div>
      </div>

      {/* Domain + Timeline + Layout Controls */}
      <div className="card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center" }}>
          {(
            [
              ["all", "All 3 Domains"],
              ["mechanistic_interpretability", "Mechanistic Interpretability"],
              ["graph_ml", "GraphML"],
              ["causal_ai", "Causal AI"],
            ] as const
          ).map(([val, label]) => (
            <button
              key={val}
              className={`btn ${domainFilter === val ? "" : "btn-secondary"}`}
              onClick={() => setDomainFilter(val)}
            >
              {label}
            </button>
          ))}

          <button
            className="btn btn-secondary"
            onClick={() => setLayoutMode((m) => (m === "triangle" ? "radial" : "triangle"))}
            title="Switch Sigma.js WebGL graph layout"
          >
            <Compass size={14} /> Layout: {layoutMode === "triangle" ? "Domain Triangle" : "Radial Hub"}
          </button>

          <div style={{ marginLeft: "auto", display: "flex", gap: 8, alignItems: "center" }}>
            <div style={{ position: "relative", width: 200 }}>
              <Search
                size={14}
                style={{ position: "absolute", left: 10, top: 11, color: "#8ea0bd" }}
              />
              <input
                className="input"
                style={{ paddingLeft: 30 }}
                placeholder="Highlight node..."
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
              />
            </div>
            <button className="btn btn-secondary" onClick={() => void load(domainFilter, maxYear)}>
              <RefreshCw size={14} /> Refresh
            </button>
          </div>
        </div>

        {/* Temporal Evolution Slider + Relation Filter Chips */}
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            gap: 14,
            alignItems: "center",
            borderTop: "1px solid var(--border)",
            paddingTop: 10,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 260 }}>
            <span className="stat-label" style={{ whiteSpace: "nowrap" }}>
              Timeline ≤ {maxYear}
            </span>
            <input
              type="range"
              min={1995}
              max={2026}
              value={maxYear}
              onChange={(e) => setMaxYear(Number(e.target.value))}
              style={{ flex: 1, accentColor: "#38bdf8" }}
            />
          </div>

          <div style={{ display: "flex", gap: 6, flexWrap: "wrap", flex: 1 }}>
            {ALL_RELATION_TYPES.map((rel) => {
              const active = activeRelations.includes(rel);
              return (
                <button
                  key={rel}
                  type="button"
                  onClick={() => toggleRelation(rel)}
                  className={`badge ${active ? "badge-mi" : ""}`}
                  style={{
                    cursor: "pointer",
                    opacity: active ? 1 : 0.45,
                    border: active ? "1px solid #38bdf8" : "1px solid var(--border)",
                  }}
                >
                  {RELATION_VERBS[rel]}
                </button>
              );
            })}
          </div>
        </div>

        {/* Interactive Shortest-Path Cross-Domain Bridge Finder */}
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            gap: 8,
            alignItems: "center",
            borderTop: "1px solid var(--border)",
            paddingTop: 10,
          }}
        >
          <span
            className="stat-label"
            style={{ display: "inline-flex", alignItems: "center", gap: 5 }}
          >
            <GitBranch size={14} /> Shortest Bridge Path:
          </span>
          <select
            className="select"
            style={{ width: 220 }}
            value={pathSource}
            onChange={(e) => setPathSource(e.target.value)}
          >
            {(data?.nodes ?? []).map((n) => (
              <option key={n.id} value={n.id}>
                {n.name}
              </option>
            ))}
          </select>
          <span style={{ color: "var(--muted)" }}>→</span>
          <select
            className="select"
            style={{ width: 220 }}
            value={pathTarget}
            onChange={(e) => setPathTarget(e.target.value)}
          >
            {(data?.nodes ?? []).map((n) => (
              <option key={n.id} value={n.id}>
                {n.name}
              </option>
            ))}
          </select>
          <button className="btn" onClick={() => void handleFindPath()}>
            Trace Path
          </button>
          {shortestPath && (
            <button
              className="btn btn-secondary"
              onClick={() => setShortestPath(null)}
            >
              Clear
            </button>
          )}
          {shortestPath && (
            <>
              <span className="badge badge-cai" style={{ marginLeft: 4 }}>
                {shortestPath.found
                  ? `${shortestPath.hop_count} hop(s): ${shortestPath.node_ids
                      .map((id) => nodeNameById.get(id) ?? id)
                      .join(" → ")}`
                  : "No path found in current graph"}
              </span>
              {shortestPath.found && onAskLineage && (
                <button
                  className="btn btn-secondary"
                  style={{ fontSize: "0.75rem", padding: "5px 10px" }}
                  onClick={() =>
                    onAskLineage(
                      `Explain the evolutionary bridge path connecting ${nodeNameById.get(shortestPath.source_id) ?? shortestPath.source_id} to ${nodeNameById.get(shortestPath.target_id) ?? shortestPath.target_id}.`,
                    )
                  }
                >
                  <MessageSquareCode size={13} /> Ask About This Path →
                </button>
              )}
            </>
          )}
        </div>
      </div>

      {error && (
        <div className="card" style={{ borderColor: "#f43f5e", color: "#fda4af" }}>
          API Error: {error}. Ensure FastAPI is running on <code>http://localhost:8000</code>.
        </div>
      )}

      {removedImpact && (
        <div
          className="card"
          style={{
            borderColor: removedImpact.is_critical_articulation ? "#ef4444" : "#fbbf24",
            display: "flex",
            alignItems: "center",
            gap: 12,
            flexWrap: "wrap",
          }}
        >
          <AlertTriangle
            size={18}
            style={{ color: removedImpact.is_critical_articulation ? "#ef4444" : "#fbbf24" }}
          />
          <div style={{ flex: 1, fontSize: "0.84rem", lineHeight: 1.45 }}>
            <strong>Tarjan What-If Simulation:</strong>{" "}
            {removedImpact.impact_summary.replace(/\*\*/g, "")}
            <div style={{ display: "flex", gap: 6, marginTop: 6, flexWrap: "wrap" }}>
              <span className="badge badge-bridge">
                Components: {removedImpact.components_before} → {removedImpact.components_after}
              </span>
              <span className="badge">Severed Edges: {removedImpact.severed_edge_ids.length}</span>
              <span className="badge badge-cai">
                Severed Bridges/Cross-Domain: {removedImpact.severed_cross_domain_edges}
              </span>
            </div>
          </div>
          <button
            className="btn btn-secondary"
            onClick={() => setRemovedImpact(null)}
          >
            <RotateCcw size={13} /> Restore Graph
          </button>
        </div>
      )}

      <div style={{ display: "grid", gridTemplateColumns: "1fr 350px", gap: 16 }}>
        <div className="card" style={{ padding: 0, overflow: "hidden", position: "relative" }}>
          <div
            ref={containerRef}
            style={{ width: "100%", height: 520, background: "#060a12" }}
          />
          {loading && (
            <div
              style={{
                position: "absolute",
                inset: 0,
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                background: "rgba(6,10,18,0.7)",
              }}
            >
              Loading Sigma.js WebGL Graph...
            </div>
          )}
          <div
            style={{
              display: "flex",
              gap: 10,
              padding: "10px 14px",
              borderTop: "1px solid var(--border)",
              flexWrap: "wrap",
            }}
          >
            <span className="badge badge-mi">● Mech Interp</span>
            <span className="badge badge-gml">● GraphML</span>
            <span className="badge badge-cai">● Causal AI</span>
            <span className="badge badge-bridge">◆ Articulation / Bridge</span>
            <span className="badge" style={{ borderColor: "#facc15", color: "#fde047" }}>
              ★ Shortest Path
            </span>
          </div>
        </div>

        <div className="card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div className="card-title">Node &amp; Lineage Inspector</div>
          {selectedNode ? (
            <>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                <span className="badge">{selectedNode.entity_type}</span>
                <span className="badge">{selectedNode.domain}</span>
                {selectedNode.is_articulation && (
                  <span className="badge badge-bridge">◆ Articulation Hub</span>
                )}
              </div>
              <h3 style={{ fontSize: "1.05rem" }}>{selectedNode.name}</h3>
              <p style={{ fontSize: "0.84rem", color: "var(--muted)", lineHeight: 1.5 }}>
                {selectedNode.description || "No description recorded."}
              </p>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                <button
                  className="btn btn-secondary"
                  style={{ fontSize: "0.74rem", padding: "4px 8px" }}
                  onClick={() => setPathSource(selectedNode.id)}
                >
                  Set as Path Source
                </button>
                <button
                  className="btn btn-secondary"
                  style={{ fontSize: "0.74rem", padding: "4px 8px" }}
                  onClick={() => setPathTarget(selectedNode.id)}
                >
                  Set as Path Target
                </button>
                <button
                  className="btn btn-danger"
                  style={{ fontSize: "0.74rem", padding: "4px 9px" }}
                  onClick={() => void handleSimulateRemoval(selectedNode.id)}
                >
                  <AlertTriangle size={12} /> Simulate Removal
                </button>
                {onAskLineage && (
                  <button
                    className="btn"
                    style={{ fontSize: "0.74rem", padding: "4px 9px" }}
                    onClick={() =>
                      onAskLineage(
                        `Trace the evolutionary lineage, refutations, and cross-domain bridges involving ${selectedNode.name}.`,
                      )
                    }
                  >
                    <MessageSquareCode size={12} /> Ask EvoGraph →
                  </button>
                )}
              </div>
              <div style={{ fontSize: "0.78rem", color: "var(--muted)" }}>
                Canonical ID: <code>{selectedNode.id}</code>
                {selectedNode.year ? ` · Year: ${selectedNode.year}` : ""}
              </div>
              <div style={{ borderTop: "1px solid var(--border)", paddingTop: 10 }}>
                <div className="stat-label" style={{ marginBottom: 8 }}>
                  Connected Evolutionary Edges ({incidentEdges.length})
                </div>
                <div
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    gap: 8,
                    maxHeight: 240,
                    overflowY: "auto",
                  }}
                >
                  {incidentEdges.map((edge) => (
                    <div
                      key={edge.id}
                      style={{
                        background: "var(--panel-elevated)",
                        border: "1px solid var(--border)",
                        borderRadius: 8,
                        padding: 8,
                        fontSize: "0.78rem",
                      }}
                    >
                      <div style={{ fontWeight: 600 }}>
                        {nodeNameById.get(edge.source_id) ?? edge.source_id}{" "}
                        <span style={{ color: "#38bdf8" }}>
                          {RELATION_VERBS[edge.relation_type] ?? edge.relation_type}
                        </span>{" "}
                        {nodeNameById.get(edge.target_id) ?? edge.target_id}
                      </div>
                      {(edge.is_bridge || edge.is_cross_domain) && (
                        <span className="badge badge-bridge" style={{ marginTop: 4 }}>
                          {edge.is_bridge ? "Tarjan Bridge" : "Cross-Domain"}
                        </span>
                      )}
                      <p style={{ color: "var(--muted)", marginTop: 4 }}>{edge.evidence}</p>
                    </div>
                  ))}
                </div>
              </div>
            </>
          ) : (
            <p style={{ color: "var(--muted)", fontSize: "0.85rem" }}>
              Click any node in the WebGL graph to inspect its lineage and bridges.
            </p>
          )}
        </div>
      </div>

      {/* Label-Propagation Research Communities Panel */}
      {communities.length > 0 && (
        <div className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div className="card-title">
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <Layers size={15} /> Detected Research Communities (Label Propagation)
            </span>
            {highlightedCommunityId !== null && (
              <button
                className="btn btn-secondary"
                style={{ fontSize: "0.76rem", padding: "4px 10px" }}
                onClick={() => setHighlightedCommunityId(null)}
              >
                Show All Communities
              </button>
            )}
          </div>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))",
              gap: 10,
            }}
          >
            {communities.map((comm) => {
              const active = highlightedCommunityId === comm.community_id;
              return (
                <div
                  key={comm.community_id}
                  onClick={() =>
                    setHighlightedCommunityId(active ? null : comm.community_id)
                  }
                  style={{
                    cursor: "pointer",
                    background: active ? "rgba(56, 189, 248, 0.12)" : "var(--panel-elevated)",
                    border: active ? "1px solid #38bdf8" : "1px solid var(--border)",
                    borderRadius: 10,
                    padding: 10,
                    fontSize: "0.8rem",
                  }}
                >
                  <div style={{ display: "flex", gap: 6, marginBottom: 6 }}>
                    <span className="badge badge-mi">Community #{comm.community_id}</span>
                    <span className="badge">{comm.member_ids.length} concepts</span>
                  </div>
                  <p style={{ color: "#cbd5e1", lineHeight: 1.45 }}>{comm.summary}</p>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
