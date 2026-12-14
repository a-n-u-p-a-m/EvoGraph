export const API_BASE =
  process.env.NEXT_PUBLIC_EVOGRAPH_API_URL ?? "http://localhost:8000";

export const WS_BASE = API_BASE.replace(/^http/, "ws");

export interface GraphNodeDTO {
  id: string;
  name: string;
  entity_type: string;
  domain: string;
  description: string;
  year: number | null;
  is_articulation: boolean;
  component_id: number | null;
  source_papers: string[];
}

export interface GraphEdgeDTO {
  id: string;
  source_id: string;
  target_id: string;
  relation_type: string;
  confidence: number;
  evidence: string;
  is_bridge: boolean;
  is_cross_domain: boolean;
  source_paper: string;
}

export interface PaperChunkDTO {
  chunk_id: string;
  paper_id: string;
  paper_title?: string;
  entity_ids: string[];
  section_heading: string;
  page_number: number;
  text: string;
}

export interface QuantitativeClaimDTO {
  claim_id: string;
  entity_id: string;
  paper_id: string;
  statement: string;
  dataset: string;
  metric: string;
  value: string;
}

export interface RuntimeStatusDTO {
  store_mode: string;
  synthesizer_mode: string;
  embedder_mode: string;
  node_count: number;
  edge_count: number;
  chunk_count: number;
  claim_count: number;
  pending_hitl_count: number;
  version: string;
}

export interface ProcessQueueResponseDTO {
  processed_jobs: number;
  committed_nodes: string[];
  extracted_claims: number;
}

export interface GraphResponseDTO {
  nodes: GraphNodeDTO[];
  edges: GraphEdgeDTO[];
  stats: {
    node_count: number;
    edge_count: number;
    articulation_count: number;
    bridge_edge_count: number;
    cross_domain_edge_count: number;
  };
}

export interface ShortestPathResponseDTO {
  source_id: string;
  target_id: string;
  found: boolean;
  hop_count: number;
  node_ids: string[];
  edges: GraphEdgeDTO[];
}

export interface ArticulationImpactDTO {
  node_id: string;
  node_name: string;
  found: boolean;
  is_critical_articulation: boolean;
  components_before: number;
  components_after: number;
  severed_edge_ids: string[];
  severed_cross_domain_edges: number;
  component_groups: string[][];
  impact_summary: string;
}

export interface Benchmark60ResultDTO {
  total_questions: number;
  answerable_total: number;
  answerable_grounded: number;
  answerable_grounding_rate: number;
  unanswerable_total: number;
  unanswerable_abstained: number;
  abstention_accuracy: number;
  raw_enum_leakage_count: number;
  avg_grounding_score: number;
  total_latency_ms: number;
  by_category: Array<{
    category: string;
    passed: number;
    total: number;
    pass_rate: number;
  }>;
}

export interface ConversationTurnDTO {
  role: "user" | "assistant";
  content: string;
  entity_names: string[];
}

export interface CommunitySummaryDTO {
  community_id: number;
  dominant_domain: string;
  member_ids: string[];
  articulation_ids: string[];
  summary: string;
}

export interface CommunitiesResponseDTO {
  count: number;
  communities: CommunitySummaryDTO[];
}

export interface CitationRefDTO {
  entity_id: string;
  edge_id?: string | null;
  source_paper?: string;
}

export interface GroundingDTO {
  is_grounded: boolean;
  grounding_score: number;
  citation_validity_ratio: number;
  lexical_support_ratio: number;
  sentence_grounding_scores?: number[];
  unverified_sentences?: string[];
  chunk_citations_verified?: number;
  verification_method?: string;
  ungrounded_entity_ids: string[];
  ungrounded_edge_ids: string[];
  abstain_recommended: boolean;
}

export interface QueryPayload {
  query: string;
  strategy: string;
  k_hop: number;
  compare_vector_rag: boolean;
  year_min?: number | null;
  year_max?: number | null;
  relation_types?: string[] | null;
  history?: ConversationTurnDTO[];
}

export interface QueryResponseDTO {
  query: string;
  effective_query?: string;
  rewritten_from_history?: boolean;
  blocked: boolean;
  cache_hit: boolean;
  answer: string;
  model_used: string;
  total_latency_ms: number;
  input_guardrail: {
    allowed: boolean;
    risk_category: string;
    blocked_reason?: string | null;
    matched_rule?: string | null;
    injection_confidence?: number;
  };
  route?: {
    complexity: string;
    estimated_hops: number;
    target_domains: string[];
    use_large_model: boolean;
    confidence: number;
  } | null;
  cypher_validation?: {
    is_valid: boolean;
    is_read_only: boolean;
    violations: string[];
  } | null;
  retrieval?: {
    strategy_name: string;
    seed_node_ids: string[];
    nodes: GraphNodeDTO[];
    edges: GraphEdgeDTO[];
    chunks?: PaperChunkDTO[];
    claims?: QuantitativeClaimDTO[];
    community_summaries?: string[];
    max_relevance_score?: number;
    bridge_edge_ids: string[];
    articulation_node_ids: string[];
    latency_ms: number;
  } | null;
  citations: CitationRefDTO[];
  grounding?: GroundingDTO | null;
  vector_baseline?: {
    answer: string;
    citations: CitationRefDTO[];
    retrieved_node_ids: string[];
    latency_ms: number;
    grounding: GroundingDTO;
  } | null;
}

export interface PendingHITLThreadDTO {
  thread_id: string;
  paper_id: string;
  title: string;
  pending_items: Array<{
    item_id: string;
    kind: string;
    summary: string;
    confidence: number;
    payload: Record<string, unknown>;
  }>;
  updated_at: string;
}

export interface PdfUploadResponseDTO {
  status: string;
  job_id: string;
  stream_message_id: string;
  paper_id: string;
  page_count: number;
  extracted_chars: number;
}

export interface TelemetryAblationsDTO {
  hot_path: {
    total_queries: number;
    blocked_queries: number;
    avg_latency_ms: number;
    semantic_cache: {
      hits: number;
      misses: number;
      hit_rate: number;
      entries?: number;
    };
  };
  track1_retrieval_topology: Array<{
    strategy_name: string;
    multihop_recall_at_k: number;
    cross_domain_recall: number;
    relation_coverage: number;
    ragas_faithfulness: number;
    p95_latency_ms: number;
  }>;
  track2_kernels_fsdp2: Array<{
    run_name: string;
    kernel_backend: string;
    sharding_strategy: string;
    reshard_after_forward: boolean;
    param_dtype: string;
    estimated_vram_ratio: number;
  }>;
  track3_moe_routing: Array<{
    variant: string;
    active_params_b: number;
    total_params_b: number;
    cross_domain_synthesis_score: number;
    expert_load_balance_entropy: number;
    relative_cost_per_query: number;
  }>;
  track4_vllm_serving: Array<{
    config_name: string;
    enable_prefix_caching: boolean;
    kv_cache_dtype: string;
    speculative_method: string;
    enable_lora: boolean;
  }>;
  track5_extraction_rails: Array<{
    threshold_tau: number;
    decoding_mode: string;
    entity_precision: number;
    entity_recall: number;
    entity_f1: number;
    duplicate_node_rate: number;
    guardrail_fpr: number;
    guardrail_fnr: number;
  }>;
  persisted_artifacts?: Record<string, unknown>;
}

export async function fetchGraph(
  domain?: string,
  yearMin?: number | null,
  yearMax?: number | null,
): Promise<GraphResponseDTO> {
  const params = new URLSearchParams();
  if (domain && domain !== "all") params.set("domain", domain);
  if (typeof yearMin === "number") params.set("year_min", String(yearMin));
  if (typeof yearMax === "number") params.set("year_max", String(yearMax));
  const qs = params.toString() ? `?${params.toString()}` : "";
  const resp = await fetch(`${API_BASE}/api/v1/graph${qs}`, { cache: "no-store" });
  if (!resp.ok) throw new Error(`Graph fetch failed (${resp.status})`);
  return resp.json();
}

export async function fetchShortestPath(
  source: string,
  target: string,
): Promise<ShortestPathResponseDTO> {
  const params = new URLSearchParams({ source, target });
  const resp = await fetch(`${API_BASE}/api/v1/graph/shortest-path?${params.toString()}`, {
    cache: "no-store",
  });
  if (!resp.ok) throw new Error(`Shortest path lookup failed (${resp.status})`);
  return resp.json();
}

export async function fetchCommunities(): Promise<CommunitiesResponseDTO> {
  const resp = await fetch(`${API_BASE}/api/v1/graph/communities`, { cache: "no-store" });
  if (!resp.ok) throw new Error(`Communities fetch failed (${resp.status})`);
  return resp.json();
}

export async function fetchArticulationImpact(nodeId: string): Promise<ArticulationImpactDTO> {
  const params = new URLSearchParams({ node_id: nodeId });
  const resp = await fetch(`${API_BASE}/api/v1/graph/articulation-impact?${params.toString()}`, {
    cache: "no-store",
  });
  if (!resp.ok) throw new Error(`Articulation impact failed (${resp.status})`);
  return resp.json();
}

export async function runBenchmark60Eval(
  mode: "fast" | "live_llm" = "fast",
): Promise<Benchmark60ResultDTO> {
  const resp = await fetch(`${API_BASE}/api/v1/eval/benchmark60?mode=${mode}`, { method: "POST" });
  if (!resp.ok) throw new Error(`60-Q benchmark failed (${resp.status})`);
  return resp.json();
}

export function streamBenchmark60Eval(
  mode: "fast" | "live_llm",
  callbacks: {
    onProgress: (p: { completed: number; total: number; category: string; passed: boolean }) => void;
    onComplete: (result: Benchmark60ResultDTO) => void;
    onError: (err: string) => void;
  },
): () => void {
  const controller = new AbortController();
  let finished = false;
  (async () => {
    try {
      const resp = await fetch(`${API_BASE}/api/v1/eval/benchmark60/stream?mode=${mode}`, {
        method: "GET",
        cache: "no-store",
        signal: controller.signal,
      });
      if (!resp.ok || !resp.body) {
        throw new Error(`60-Q stream failed (${resp.status})`);
      }
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const parts = buf.split("\n\n");
        buf = parts.pop() ?? "";
        for (const chunk of parts) {
          const line = chunk.trim();
          if (!line.startsWith("data:")) continue;
          const evt = JSON.parse(line.slice(5).trim());
          if (evt.type === "progress") {
            callbacks.onProgress(evt);
          } else if (evt.type === "complete" && evt.result) {
            finished = true;
            callbacks.onComplete(evt.result);
          }
        }
      }
      if (!finished && !controller.signal.aborted) {
        callbacks.onError("60-Q benchmark stream ended before completion.");
      }
    } catch (e) {
      if (controller.signal.aborted) return;
      callbacks.onError(e instanceof Error ? e.message : String(e));
    }
  })();
  return () => controller.abort();
}

export async function runQuery(payload: QueryPayload): Promise<QueryResponseDTO> {
  const resp = await fetch(`${API_BASE}/api/v1/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(`Query failed (${resp.status})`);
  return resp.json();
}

export function streamQueryWS(
  payload: QueryPayload,
  callbacks: {
    onToken: (delta: string) => void;
    onComplete: (response: QueryResponseDTO) => void;
    onError: (err: string) => void;
  },
): () => void {
  const ws = new WebSocket(`${WS_BASE}/api/v1/ws/query`);
  let completed = false;
  let closedByCaller = false;
  ws.onopen = () => ws.send(JSON.stringify(payload));
  ws.onmessage = (event) => {
    try {
      const msg = JSON.parse(event.data);
      if (msg.type === "token" && typeof msg.delta === "string") {
        callbacks.onToken(msg.delta);
      } else if (msg.type === "complete") {
        completed = true;
        callbacks.onComplete(msg.response);
      }
    } catch (e) {
      completed = true;
      callbacks.onError(String(e));
    }
  };
  ws.onerror = () => {
    if (!completed && !closedByCaller) {
      completed = true;
      callbacks.onError("WebSocket connection error — verify FastAPI is running on :8000.");
    }
  };
  ws.onclose = () => {
    if (!completed && !closedByCaller) {
      callbacks.onError("Stream closed before completion — please retry your query.");
    }
  };
  return () => {
    closedByCaller = true;
    if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
      ws.close();
    }
  };
}

export async function submitIngestion(payload: {
  paper_id: string;
  title: string;
  domain_hint: string;
  year: number;
  raw_text: string;
}): Promise<{ status: string; job_id: string; stream_message_id: string }> {
  const resp = await fetch(`${API_BASE}/api/v1/ingest`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(`Ingestion submit failed (${resp.status})`);
  return resp.json();
}

export async function uploadPdfIngestion(
  file: File,
  domainHint: string,
  year?: number | null,
): Promise<PdfUploadResponseDTO> {
  const form = new FormData();
  form.append("file", file);
  form.append("domain_hint", domainHint);
  if (typeof year === "number" && !Number.isNaN(year)) {
    form.append("year", String(year));
  }
  const resp = await fetch(`${API_BASE}/api/v1/ingest/pdf`, {
    method: "POST",
    body: form,
  });
  if (!resp.ok) {
    const txt = await resp.text();
    throw new Error(`PDF upload failed (${resp.status}): ${txt}`);
  }
  return resp.json();
}

export async function fetchPendingHITL(): Promise<{
  count: number;
  threads: PendingHITLThreadDTO[];
}> {
  const resp = await fetch(`${API_BASE}/api/v1/hitl/pending`, { cache: "no-store" });
  if (!resp.ok) throw new Error(`HITL fetch failed (${resp.status})`);
  return resp.json();
}

export async function reviewHITL(
  threadId: string,
  decisions: Array<{ item_id: string; approved: boolean; reviewer_note?: string }>,
): Promise<{ status: string; thread_id: string }> {
  const resp = await fetch(`${API_BASE}/api/v1/hitl/${encodeURIComponent(threadId)}/review`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ decisions }),
  });
  if (!resp.ok) throw new Error(`HITL review failed (${resp.status})`);
  return resp.json();
}

export async function rollbackLastMutation(): Promise<{
  status: string;
  undone_commands: string[];
}> {
  const resp = await fetch(`${API_BASE}/api/v1/hitl/rollback`, { method: "POST" });
  if (!resp.ok) {
    const txt = await resp.text();
    throw new Error(`Rollback failed (${resp.status}): ${txt}`);
  }
  return resp.json();
}

export async function fetchRuntimeStatus(): Promise<RuntimeStatusDTO> {
  const resp = await fetch(`${API_BASE}/api/v1/status`, { cache: "no-store" });
  if (!resp.ok) throw new Error(`Status fetch failed (${resp.status})`);
  return resp.json();
}

export async function processQueuedIngestionNow(): Promise<ProcessQueueResponseDTO> {
  const resp = await fetch(`${API_BASE}/api/v1/ingest/process-now`, { method: "POST" });
  if (!resp.ok) throw new Error(`Queue processing failed (${resp.status})`);
  return resp.json();
}

export async function fetchTelemetryAblations(
  refresh = false,
): Promise<TelemetryAblationsDTO> {
  const qs = refresh ? "?refresh=true" : "";
  const resp = await fetch(`${API_BASE}/api/v1/telemetry/ablations${qs}`, { cache: "no-store" });
  if (!resp.ok) throw new Error(`Telemetry fetch failed (${resp.status})`);
  return resp.json();
}
