"use client";

import { useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";
import { fetchTelemetryAblations, TelemetryAblationsDTO } from "@/lib/api";

export default function TelemetryDashboard() {
  const [data, setData] = useState<TelemetryAblationsDTO | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    setError(null);
    try {
      setData(await fetchTelemetryAblations());
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  useEffect(() => {
    void load();
  }, []);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <h2 style={{ fontSize: "1.05rem" }}>Live Telemetry &amp; 5-Track Experimentation Matrix</h2>
        <button className="btn btn-secondary" onClick={() => void load()}>
          <RefreshCw size={14} /> Refresh Metrics
        </button>
      </div>

      {error && (
        <div className="card" style={{ borderColor: "#f43f5e", color: "#fda4af" }}>
          {error}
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
            <div className="card-title">Track 1 — Retrieval &amp; Topology Ablation (Golden 30-Paper Benchmark)</div>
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
                    <td>
                      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                        <span>{(row.multihop_recall_at_k * 100).toFixed(1)}%</span>
                        <div className="bar-track" style={{ maxWidth: 110 }}>
                          <div
                            className="bar-fill"
                            style={{ width: `${row.multihop_recall_at_k * 100}%` }}
                          />
                        </div>
                      </div>
                    </td>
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
              <div className="card-title">Track 2 — Kernels &amp; FSDP2 Sharding Matrix ({data.track2_kernels_fsdp2.length} Configs)</div>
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
                      <td><code>{row.kernel_backend}</code></td>
                      <td><code>{row.sharding_strategy}</code></td>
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
                      <td><code>{row.config_name}</code></td>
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
        </>
      )}
    </div>
  );
}
