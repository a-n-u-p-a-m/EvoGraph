"use client";

import { useEffect, useRef, useState } from "react";
import { Play, RefreshCw, ShieldCheck, Square } from "lucide-react";
import {
  Benchmark60ResultDTO,
  fetchTelemetryAblations,
  streamBenchmark60Eval,
  TelemetryAblationsDTO,
} from "@/lib/api";

export default function TelemetryDashboard() {
  const [data, setData] = useState<TelemetryAblationsDTO | null>(null);
  const [loadingMetrics, setLoadingMetrics] = useState(false);
  const [bench60, setBench60] = useState<Benchmark60ResultDTO | null>(null);
  const [runningBench, setRunningBench] = useState<null | "fast" | "live_llm">(null);
  const [benchProgress, setBenchProgress] = useState<{
    completed: number;
    total: number;
    category: string;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const cancelRef = useRef<(() => void) | null>(null);

  const load = async (refresh = false) => {
    setLoadingMetrics(true);
    setError(null);
    try {
      const res = await fetchTelemetryAblations(refresh);
      setData(res);
      // Pre-populate persisted live GPU 60-Q result if user hasn't run one in this session yet
      const saved60 = res.persisted_artifacts?.["live_benchmark60_postfix.json"] as
        | Benchmark60ResultDTO
        | undefined;
      if (saved60 && !bench60) {
        setBench60(saved60);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoadingMetrics(false);
    }
  };

  const handleRunBenchmark60 = (mode: "fast" | "live_llm") => {
    cancelRef.current?.();
    setRunningBench(mode);
    setBenchProgress({ completed: 0, total: 60, category: "starting" });
    setError(null);
    cancelRef.current = streamBenchmark60Eval(mode, {
      onProgress: (p) =>
        setBenchProgress({ completed: p.completed, total: p.total, category: p.category }),
      onComplete: (res) => {
        setBench60(res);
        setRunningBench(null);
        setBenchProgress(null);
        cancelRef.current = null;
        void load(false);
      },
      onError: (msg) => {
        setError(msg);
        setRunningBench(null);
        setBenchProgress(null);
        cancelRef.current = null;
      },
    });
  };

  const handleCancelBenchmark60 = () => {
    cancelRef.current?.();
    cancelRef.current = null;
    setRunningBench(null);
    setBenchProgress(null);
  };

  useEffect(() => {
    void load(false);
    return () => {
      cancelRef.current?.();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const persistedKeys = Object.keys(data?.persisted_artifacts ?? {});

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
        <h2 style={{ fontSize: "1.05rem" }}>Live Telemetry &amp; 5-Track Experimentation Matrix</h2>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <button
            className="btn"
            disabled={runningBench !== null}
            onClick={() => handleRunBenchmark60("fast")}
            title="Evaluates all 60 questions against live Neo4j + neural embeddings in ~2–4s"
          >
            <Play size={14} />{" "}
            {runningBench === "fast" ? "Running Fast 60-Q..." : "Run Fast 60-Q Benchmark (~3s)"}
          </button>
          <button
            className="btn btn-secondary"
            disabled={runningBench !== null}
            onClick={() => handleRunBenchmark60("live_llm")}
            title="Runs all 60 questions through live RTX 4050 Ollama LLM (~4–5 min, cancelable)"
          >
            <Play size={14} />{" "}
            {runningBench === "live_llm" ? "Running Full GPU 60-Q..." : "Run Full GPU LLM 60-Q"}
          </button>
          {runningBench !== null && (
            <button
              className="btn btn-secondary"
              style={{ borderColor: "#f43f5e", color: "#fda4af" }}
              onClick={handleCancelBenchmark60}
            >
              <Square size={13} /> Stop
            </button>
          )}
          <button
            className="btn btn-secondary"
            disabled={loadingMetrics}
            onClick={() => void load(true)}
          >
            <RefreshCw size={14} /> {loadingMetrics ? "Refreshing..." : "Refresh Metrics"}
          </button>
        </div>
      </div>

      {benchProgress && (
        <div className="card" style={{ display: "flex", flexDirection: "column", gap: 6, borderColor: "#38bdf8" }}>
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.82rem" }}>
            <span>
              Evaluating question <strong>{benchProgress.completed}</strong> / {benchProgress.total}{" "}
              (<code>{benchProgress.category}</code>)
            </span>
            <span style={{ color: "var(--muted)" }}>
              {Math.round((benchProgress.completed / Math.max(benchProgress.total, 1)) * 100)}%
            </span>
          </div>
          <div className="bar-track">
            <div
              className="bar-fill"
              style={{
                width: `${(benchProgress.completed / Math.max(benchProgress.total, 1)) * 100}%`,
                background: "#38bdf8",
              }}
            />
          </div>
        </div>
      )}

      {loadingMetrics && !data && (
        <div className="card" style={{ color: "var(--muted)", fontSize: "0.85rem" }}>
          Loading live telemetry &amp; Track 1–5 ablation matrix...
        </div>
      )}

      {error && (
        <div className="card" style={{ borderColor: "#f43f5e", color: "#fda4af" }}>
          {error}
        </div>
      )}

      {/* Live 60-Question Benchmark Card */}
      {bench60 && (
        <div className="card" style={{ display: "flex", flexDirection: "column", gap: 12, borderColor: "#38bdf8" }}>
          <div className="card-title">
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <ShieldCheck size={15} /> Live 60-Question Benchmark Results (50 Multi-Hop + 10 Abstention)
            </span>
            <span className="badge badge-gml">{bench60.total_latency_ms} ms total</span>
          </div>

          <div className="stat-grid">
            <div className="stat-box">
              <div className="stat-label">Answerable Grounded</div>
              <div className="stat-val" style={{ color: "#34d399" }}>
                {bench60.answerable_grounded}/{bench60.answerable_total} (
                {(bench60.answerable_grounding_rate * 100).toFixed(0)}%)
              </div>
            </div>
            <div className="stat-box">
              <div className="stat-label">Abstention Accuracy</div>
              <div className="stat-val" style={{ color: "#38bdf8" }}>
                {bench60.unanswerable_abstained}/{bench60.unanswerable_total} (
                {(bench60.abstention_accuracy * 100).toFixed(0)}%)
              </div>
            </div>
            <div className="stat-box">
              <div className="stat-label">Raw ALL_CAPS Leakage</div>
              <div
                className="stat-val"
                style={{ color: bench60.raw_enum_leakage_count === 0 ? "#34d399" : "#f43f5e" }}
              >
                {bench60.raw_enum_leakage_count}
              </div>
            </div>
            <div className="stat-box">
              <div className="stat-label">Avg Grounding Score</div>
              <div className="stat-val">{(bench60.avg_grounding_score * 100).toFixed(1)}%</div>
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            {bench60.by_category.map((cat) => (
              <div
                key={cat.category}
                style={{ display: "grid", gridTemplateColumns: "140px 1fr 90px", gap: 10, alignItems: "center", fontSize: "0.8rem" }}
              >
                <code>{cat.category}</code>
                <div className="bar-track">
                  <div
                    className="bar-fill"
                    style={{
                      width: `${cat.pass_rate * 100}%`,
                      background: cat.category === "unanswerable" ? "#fbbf24" : "#34d399",
                    }}
                  />
                </div>
                <span style={{ textAlign: "right", color: "var(--muted)" }}>
                  {cat.passed}/{cat.total} ({(cat.pass_rate * 100).toFixed(0)}%)
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {data && (
        <>
          <div className="stat-grid">
            <div className="stat-box">
              <div className="stat-label">Hot Path Queries</div>
              <div className="stat-val">{data.hot_path.total_queries}</div>
            </div>
            <div className="stat-box">
              <div className="stat-label">Guardrail Blocks</div>
              <div className="stat-val" style={{ color: "#f43f5e" }}>
                {data.hot_path.blocked_queries}
              </div>
            </div>
            <div className="stat-box">
              <div className="stat-label">Avg Latency</div>
              <div className="stat-val">{data.hot_path.avg_latency_ms} ms</div>
            </div>
            <div className="stat-box">
              <div className="stat-label">Semantic Cache Hit Rate</div>
              <div className="stat-val" style={{ color: "#34d399" }}>
                {(data.hot_path.semantic_cache.hit_rate * 100).toFixed(1)}%
              </div>
            </div>
          </div>

          <div className="card">
            <div className="card-title">
              <span>Track 1 — Retrieval &amp; Topology Ablation (Golden 30-Paper Benchmark)</span>
              <span className="badge badge-mi">Visual Comparison</span>
            </div>

            {/* Visual Grouped Bar Comparison Chart */}
            <div style={{ display: "flex", flexDirection: "column", gap: 8, marginBottom: 14 }}>
              {data.track1_retrieval_topology.map((row) => (
                <div
                  key={`chart-${row.strategy_name}`}
                  style={{
                    display: "grid",
                    gridTemplateColumns: "130px 1fr 1fr 1fr",
                    gap: 10,
                    alignItems: "center",
                    fontSize: "0.76rem",
                  }}
                >
                  <code>{row.strategy_name}</code>
                  <div>
                    <div style={{ color: "var(--muted)", marginBottom: 2 }}>
                      Recall {(row.multihop_recall_at_k * 100).toFixed(0)}%
                    </div>
                    <div className="bar-track">
                      <div
                        className="bar-fill"
                        style={{ width: `${row.multihop_recall_at_k * 100}%`, background: "#38bdf8" }}
                      />
                    </div>
                  </div>
                  <div>
                    <div style={{ color: "var(--muted)", marginBottom: 2 }}>
                      Cross-Domain {(row.cross_domain_recall * 100).toFixed(0)}%
                    </div>
                    <div className="bar-track">
                      <div
                        className="bar-fill"
                        style={{ width: `${row.cross_domain_recall * 100}%`, background: "#fbbf24" }}
                      />
                    </div>
                  </div>
                  <div>
                    <div style={{ color: "var(--muted)", marginBottom: 2 }}>
                      Faithfulness {(row.ragas_faithfulness * 100).toFixed(0)}%
                    </div>
                    <div className="bar-track">
                      <div
                        className="bar-fill"
                        style={{ width: `${row.ragas_faithfulness * 100}%`, background: "#34d399" }}
                      />
                    </div>
                  </div>
                </div>
              ))}
            </div>

            <table className="table">
              <thead>
                <tr>
                  <th>Strategy</th>
                  <th>Multi-Hop Recall@k</th>
                  <th>Cross-Domain Recall</th>
                  <th>Ragas Faithfulness</th>
                  <th>p95 Latency</th>
                </tr>
              </thead>
              <tbody>
                {data.track1_retrieval_topology.map((row) => (
                  <tr key={row.strategy_name}>
                    <td>
                      <code>{row.strategy_name}</code>
                    </td>
                    <td>{(row.multihop_recall_at_k * 100).toFixed(1)}%</td>
                    <td>{(row.cross_domain_recall * 100).toFixed(1)}%</td>
                    <td>{(row.ragas_faithfulness * 100).toFixed(1)}%</td>
                    <td>{row.p95_latency_ms} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="split-2">
            <div className="card">
              <div className="card-title">Track 3 — MoE &amp; Routing Comparison</div>
              <table className="table">
                <thead>
                  <tr>
                    <th>Model Variant</th>
                    <th>Active / Total</th>
                    <th>Synthesis Score</th>
                    <th>Balance Entropy</th>
                    <th>Rel. Cost</th>
                  </tr>
                </thead>
                <tbody>
                  {data.track3_moe_routing.map((row) => (
                    <tr key={row.variant}>
                      <td>
                        <code>{row.variant}</code>
                      </td>
                      <td>
                        {row.active_params_b}B / {row.total_params_b}B
                      </td>
                      <td>{(row.cross_domain_synthesis_score * 100).toFixed(0)}%</td>
                      <td>{row.expert_load_balance_entropy.toFixed(2)}</td>
                      <td>{row.relative_cost_per_query}x</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="card">
              <div className="card-title">Track 5 — Extraction &amp; Entity Resolution Sweep</div>
              <table className="table">
                <thead>
                  <tr>
                    <th>Threshold τ</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>Duplicate Rate</th>
                    <th>Guardrail FPR</th>
                  </tr>
                </thead>
                <tbody>
                  {data.track5_extraction_rails.map((row) => (
                    <tr key={`${row.threshold_tau}-${row.decoding_mode}`}>
                      <td>{row.threshold_tau}</td>
                      <td>{(row.entity_precision * 100).toFixed(1)}%</td>
                      <td>{(row.entity_recall * 100).toFixed(1)}%</td>
                      <td>{(row.duplicate_node_rate * 100).toFixed(1)}%</td>
                      <td>{(row.guardrail_fpr * 100).toFixed(1)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="split-2">
            <div className="card">
              <div className="card-title">
                Track 2 — Kernels &amp; FSDP2 Sharding Matrix ({data.track2_kernels_fsdp2.length}{" "}
                Configs)
              </div>
              <table className="table">
                <thead>
                  <tr>
                    <th>Kernel</th>
                    <th>Sharding</th>
                    <th>Reshard</th>
                    <th>Est. VRAM Ratio</th>
                  </tr>
                </thead>
                <tbody>
                  {data.track2_kernels_fsdp2.slice(0, 6).map((row) => (
                    <tr key={row.run_name}>
                      <td>
                        <code>{row.kernel_backend}</code>
                      </td>
                      <td>
                        <code>{row.sharding_strategy}</code>
                      </td>
                      <td>{row.reshard_after_forward ? "True" : "False"}</td>
                      <td>{(row.estimated_vram_ratio * 100).toFixed(0)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="card">
              <div className="card-title">Track 4 — vLLM Serving Sweep Configurations</div>
              <table className="table">
                <thead>
                  <tr>
                    <th>Config</th>
                    <th>APC</th>
                    <th>KV Cache</th>
                    <th>SpecDec</th>
                    <th>Multi-LoRA</th>
                  </tr>
                </thead>
                <tbody>
                  {data.track4_vllm_serving.map((row) => (
                    <tr key={row.config_name}>
                      <td>
                        <code>{row.config_name}</code>
                      </td>
                      <td>{row.enable_prefix_caching ? "On" : "Off"}</td>
                      <td>{row.kv_cache_dtype}</td>
                      <td>{row.speculative_method}</td>
                      <td>{row.enable_lora ? "On" : "Off"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {persistedKeys.length > 0 && (
            <div className="card">
              <div className="card-title">
                Persisted Local Experiment Artifacts ({persistedKeys.length})
              </div>
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                {persistedKeys.map((k) => (
                  <span key={k} className="badge badge-gml">
                    data/experiments/{k}
                  </span>
                ))}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
