# EvoGraph — Living Explanation & Engineering Log

> **Purpose:** This document explains *what* is being built, *why* each architectural and engineering decision was made, and *how* all moving parts fit together as we progress through the phases in [`ROADMAP.md`](ROADMAP.md). Every completed phase adds a new section and updates the Running Log below.

---

## Running Progress Log

| Phase | Status | Summary of What Was Built | Verification Performed |
|---|---|---|---|
| **Phase 0** | Completed | Monorepo layout, `pyproject.toml`, layered Pydantic v2 config (`config/default.yaml` + `EVOGRAPH_*` env overrides), OpenTelemetry/logging spine, multi-stage Dockerfiles (`api`, `worker`, `web`), `docker-compose.yml` (Neo4j, Redis, Postgres, MLflow, Langfuse, OTEL, Prometheus, Grafana), GitHub Actions CI, 5-layer `tests/` layout. | `ruff check src tests` + `pytest tests/unit -v` passing locally. |
| **Phase 1** | Completed | Typed multi-domain evolutionary ontology (`ontology.py`), Neo4j 5.24 schema & native vector index manager (`schema.py`), `GraphRepository` (Neo4j + transactional In-Memory), `UnitOfWork`, reversible `GraphCommand` + `CommandManager`, thread-safe `CircuitBreaker`, and iterative/incremental `TarjanStructuralEngine`. | `ruff check`, `mypy src`, and `pytest tests/unit -v` (21 tests including Hypothesis property-based Tarjan, incremental parity, & UoW rollback invariants) all passing. |
| **Phase 2** | Completed | `xgrammar` structured schemas & static prefix-cached system prompts (`schemas.py`), vLLM launch arg builder & Track 4 sweep matrix (`vllm_launch.py`), GPU Compose overlay (`infra/serving/vllm-compose.gpu.yml`), async `VLLMModelClient` (retries, Circuit Breaker, `<think>` parsing, TTFT/TPOT streaming), and `CascadeRouterClient` (`Qwen3-4B` ↔ `Qwen3-30B-A3B`). | `ruff check`, `mypy src`, and `pytest tests/unit -v` (28 tests) all passing. |
| **Phase 3** | Completed | Cold Path 1: Redis Streams + DLQ (`queue.py`), Docling/MinerU/StructuredText parsers (`parser.py`), PostgreSQL/In-Memory checkpoints (`checkpoints.py`), `CharNgramHashEmbedder` (`embeddings.py`), 6-stage Chain of Responsibility (`stages.py`), cyclic LangGraph-compatible `IngestionAgent` + worker (`agent.py`), Golden 30-paper corpus (`seed_corpus.py`), Track 5 sweep (`track5_eval.py`), and Testcontainers Layer 3 suite. | `ruff check`, `mypy src`, and `pytest tests/unit -v` (33 tests) all passing; Layer 3 Testcontainers ready for Docker daemon. |
| **Phase 4** | Completed | Hot Path: Input prompt-injection/topic rails (`input_rails.py`), deterministic read-only Cypher AST validator (`cypher_ast.py`), Output Citation-Grounding Verifier (`grounding.py`), Redis/In-Memory Semantic Cache (`semantic_cache.py`), Strategy Complexity Routers (`complexity_router.py`), 4 Dual-Level GraphRAG Retrievers (`retrievers.py`), Track 1 evaluator (`track1_eval.py`), `HotPathQueryService` (`service.py`), Async FastAPI Gateway + WebSockets + `/metrics` (`main.py`), and Layer 4 CI Gates (`tests/eval/`). | `ruff check`, `mypy src`, Layer 1 (`tests/unit`, 40 tests) & Layer 4 (`tests/eval`, 2 CI gates) all passing; GitHub Actions CI wired for Layers 1 & 4. |
| **Phase 5** | Completed | Cold Path 2: Ray Data parallel multi-hop trajectory generator (`synthetic_data.py`), Liger Kernel patcher & custom tiled `@triton.jit` fused SwiGLU kernel (`swiglu_triton.py`), 4-expert MoLE with Top-$k$ router & Switch load-balancing loss (`mole.py`), Strategy-swappable FSDP2 + fault-tolerant PyTorch DCP (`fsdp2_trainer.py`), Tracks 2–3 evaluators, and Pyramid Layer 2 tests. | `ruff`, `mypy`, and Layer 2 (`tests/kernels`) passing (tiled SwiGLU equivalence, MoLE aux loss bounds, 1-vs-2-vs-4 worker parity, mid-epoch worker-kill DCP recovery). |
| **Phase 6** | Completed | 4-screen Next.js 15 + TypeScript + Sigma.js WebGL interactive demo app (`web/`): Multi-Domain Graph Explorer, Split-Pane Q&A (*Compare vs. Vector RAG*), Live Ingestion & HITL Queue, and 5-Track Telemetry/Ablation Dashboard. | `tsc --noEmit` & `npm run build` production Next.js bundle passing with 0 errors. |
| **Phase 7 (Pre-Cloud)** | Completed *(Cloud Deployment Intentionally Deferred)* | Chaos fault-injection transport (`src/evograph/chaos/fault_injector.py` simulating HTTP 429s, worker crashes, truncated JSON, invalid mutating Cypher, and hallucinated citations), Locust concurrent load script (`tests/chaos/locustfile.py`), and automated Pyramid Layer 5 chaos suite (`tests/chaos/test_chaos_resilience.py`). | `ruff`, `mypy`, and all Pyramid Layers 1, 2, 4, and 5 passing (50 automated tests). |
| **v2 Platform Upgrade** | Completed | Full-text arXiv PDF chunking (`196` indexed chunks, `:Chunk` vector index), natural-language Markdown synthesis with numbered `[1]` citations & zero raw `ALL_CAPS` edge leakage, Ollama/vLLM auto-detection (`local_llm.py`), dense `bge-small-en-v1.5` embedder + RRF + bridge-weighted PPR + cross-encoder reranker + label-propagation communities + shortest-path explorer, self-healing NL2Cypher, semantic/DeBERTa prompt-injection classifier + sentence-level NLI grounding, 60-question benchmark (incl. 10 unanswerable abstention queries), Triton SwiGLU backward + Top-$k$ MoE gating kernels, 4-bit QLoRA + MoLE GRPO grounding alignment trainer, OpenAlex metadata enricher, Langfuse trace logging, pre-built Grafana dashboards, and upgraded Next.js + Sigma.js UI (Markdown + clickable citation/PDF drawer, timeline slider, relation filter chips, shortest-path gold highlighter, community clusters, and drag-and-drop PDF upload). | `ruff`, `mypy` (50 source files, 0 errors), 60/60 `pytest` tests across Layers 1/2/4/5, and Next.js 15 `tsc --noEmit` + `next build` all passing. |
| **v3 Polish & Live Pipeline** | Completed | Layout-aware PDF cleaner (`pdf_cleaner.py`: de-hyphenation, email/watermark/axis-tick stripping, canonical section detection, numeric claim extraction), seeded `QuantitativeClaim`s & Markdown empirical comparison tables in Q&A, Mode A + Mode B Ollama/vLLM & cached neural BGE embedder auto-detection, live SSE token streaming (`stream_tokens`), FastAPI `lifespan` background ingestion worker + `POST /api/v1/ingest/process-now` + `GET /api/v1/status`, 60-question blocking Layer 4 CI gate, QLoRA PEFT recipe & Ollama `Modelfile` export, and Web UI live status bar, Markdown table renderer, query history, Markdown/BibTeX export, and *"Ask EvoGraph →"* cross-screen lineage jump. | `ruff`, `mypy`, 62/62 `pytest` tests (including 60-question Layer 4 CI gate), and Next.js 15 `tsc --noEmit` + `next build` all passing. |
| **v4 Interactive & Hardening Upgrade** | Completed | Multi-turn conversational Q&A with coreference query rewriting (`ConversationTurn`, `rewrite_followup_query`), interactive Tarjan What-If Articulation Removal (`simulate_articulation_removal` + `GET /api/v1/graph/articulation-impact` + fractured component visualization in `GraphExplorer`), live `POST /api/v1/eval/benchmark60` runner & visual comparison charts in `TelemetryDashboard`, runnable 25-PDF auto-extraction (`scripts/extract_corpus_to_graph.py`) & 4-bit NF4 QLoRA trainer (`scripts/train_qlora_mole.py`), API gateway security (`security.py`: optional `EVOGRAPH_API_KEY` write-route auth, sliding-window rate limiter with `429` + `X-RateLimit-*`, `25 MiB` PDF upload cap), Vitest frontend unit tests (`web/src/lib/__tests__/markdown.test.ts`), and 3-job full-stack GitHub Actions CI (`ci.yml`: backend + web + docker compose validate). | `ruff`, `mypy`, 66/66 `pytest` tests, Vitest 3/3 frontend tests, and Next.js 15 `tsc --noEmit` + `next build` all passing. |

---

## Big-Picture Mental Model: Why EvoGraph Is Shaped This Way

Standard Retrieval-Augmented Generation (RAG) chops PDFs into flat text chunks and retrieves the top-$k$ similar paragraphs. That fails on research lineage questions like *"How did Activation Patching in Mechanistic Interpretability borrow from Causal Abstraction and influence Causal GNNs?"* because the answer lives in **multi-hop typed relationships across domains**, not in one paragraph.

EvoGraph solves this by strictly separating **three execution speeds** (the Dual-Path Architecture):

1. **Hot Path (Milliseconds–Seconds — Live User Queries):**
   - `Next.js + Sigma.js UI → FastAPI Gateway → Input Guardrails → Redis Semantic Cache → Complexity Router → Dual-Level GraphRAG Retriever (Neo4j Native Vector + Bridge-Aware Cypher) → vLLM Cascade (Qwen3-4B / Qwen3-30B-A3B) → Output Grounding Guardrails`.
   - **Rule:** Strictly **read-only** against Neo4j (enforced deterministically by a Cypher AST Validator in Phase 4) so user prompts can never mutate or corrupt the graph.
2. **Cold Path 1 (Seconds–Minutes — Asynchronous Autonomous Ingestion):**
   - `Redis Streams → LangGraph State Machine (Docling/MinerU Parse → Structured Triplet Extraction → Entity Resolution → Conflict Check → HITL Gate → Atomic Neo4j Commit + Incremental Tarjan Bridge Recomputation)` backed by **PostgreSQL checkpoints**.
   - **Why decoupled?** Parsing PDFs, extracting triplets, resolving entities, and waiting for human approval on conflicting claims cannot block live queries. Redis Streams buffers ingestion jobs, and PostgreSQL checkpoints let LangGraph pause for Human-in-the-Loop (HITL) review and resume reliably even after a crash.
3. **Cold Path 2 (Minutes–Hours — Offline Distributed Learning & MoE Adaptation):**
   - `Ray Data (synthetic multi-hop trajectories) → Ray Train + PyTorch FSDP2 + PyTorch DCP + Liger/Triton kernels + 4-expert MoLE → MLflow Registry & AWS S3 → vLLM Multi-LoRA / Quantized Serving`.
   - **Why decoupled?** Live facts stay fresh in Neo4j while domain reasoning & NL2Cypher skills are continuously adapted in LoRA experts and promoted safely via MLflow.

---

## Phase 0 Walkthrough: Scaffold, Local Infrastructure & Observability Spine

### 1. Why a `src/`-Layout Monorepo (`src/evograph/`)?
We chose Python's **`src/` layout** (`src/evograph/...`) packaged via `hatchling` in `pyproject.toml`:
- **Prevents accidental import bugs:** Tests run against the actual package structure (`pythonpath = ["src"]`) rather than accidentally shadowing modules from the working directory.
- **Clean architectural boundaries:** Every subsystem from the specification maps 1-to-1 to a dedicated subpackage:
  - `evograph/graph/` — Ontology, Neo4j Repository/UoW, Command/Circuit Breaker, Tarjan engine *(Phase 1)*
  - `evograph/serving/` — vLLM Small/Large Cascade client & `xgrammar` schemas *(Phase 2)*
  - `evograph/ingestion/` — Redis Streams worker & LangGraph cyclic agent *(Phase 3)*
  - `evograph/retrieval/` — Semantic Cache, Complexity Router, Dual-Level GraphRAG *(Phase 4)*
  - `evograph/guardrails/` — Input rails, Cypher AST Validator, Citation-Grounding Verifier *(Phase 4)*
  - `evograph/api/` — FastAPI Gateway + WebSockets *(Phase 0 skeleton → Phase 4 full API)*
  - `evograph/training/` — Ray Data/Train, FSDP2, DCP, MoLE *(Phase 5)*
  - `evograph/kernels/` — Liger Kernel integration & custom Triton kernels *(Phase 5)*
- **Grouped optional dependencies (`pyproject.toml`):** Heavy GPU/training libraries (`torch`, `triton`, `liger-kernel`, `ray`, `vllm`) are separated into `[serving]`, `[train]`, `[ingestion]`, `[eval]`, and `[dev]` extras. This keeps the CPU-only FastAPI gateway container slim while letting GPU workers install accelerator dependencies cleanly.

### 2. Layered Configuration (`config/default.yaml` + `src/evograph/config.py`)
Hardcoding URLs, thresholds, or file paths inside modules causes brittle tests and painful deployments. Instead:
- **`config/default.yaml`** declares single-source-of-truth defaults for domains (`mechanistic_interpretability`, `graph_ml`, `causal_ai`), Neo4j vector index dimensions, Redis cache/stream keys, PostgreSQL DSN components, vLLM cascade endpoints (`Qwen3-4B` Non-Thinking + `Qwen3-30B-A3B` Thinking), ingestion thresholds, retrieval defaults, guardrails, and observability endpoints.
- **`src/evograph/config.py`** validates everything through strict **Pydantic v2** models (`EvoGraphConfig`) and overlays any `EVOGRAPH_*` environment variables on top of YAML defaults. That way:
  - Local dev works out-of-the-box with `config/default.yaml`
  - Docker Compose / AWS ECS inject container hostnames (`EVOGRAPH_NEO4J_URI=bolt://neo4j:7687`) without editing code
  - Unit tests can inject deterministic `env={...}` dictionaries with zero global state pollution.

### 3. Local Containerized Backing Stores & Observability (`docker-compose.yml`)
Every stateful dependency in the EvoGraph spec is wired into `docker-compose.yml`:
- **Neo4j 5.24 (`7474` HTTP, `7687` Bolt):** Holds the typed evolutionary knowledge graph AND native vector index so hybrid vector + Cypher traversal happens inside a single database without dual-write drift.
- **Redis 7.4 (`6379`, AOF persistence enabled):** Plays two distinct roles:
  1. **Hot Path:** Semantic Cache for low-latency repeat/near-duplicate queries.
  2. **Cold Path 1:** Redis Streams durable message queue decoupling paper submissions from LangGraph workers.
- **PostgreSQL 16 (`5432`) + `infra/postgres/init-databases.sql`:** One lightweight local Postgres container initializes **three isolated databases** on first boot:
  - `evograph_checkpoints` — LangGraph cyclic ingestion state checkpoints & HITL audit state
  - `mlflow_db` — MLflow experiment tracking & model registry metadata
  - `langfuse_db` — Langfuse LLM prompt/trace storage
- **MLflow (`5000`):** Tracks all 5 experimentation tracks from the specification (Retrieval & Topology, Kernels & FSDP2, MoE & Routing, vLLM Serving, Extraction & Rails) and acts as our Model Registry.
- **Langfuse (`3001`):** Captures LLM-specific traces (prompts, token usage, cascade escalations, grounding scores).
- **OpenTelemetry Collector (`4317`/`4318`) → Prometheus (`9090`) → Grafana (`3002`):**
  - `src/evograph/telemetry.py` wires OTLP trace/metric export gracefully (falling back cleanly to structured logging when running lightweight unit tests offline).
  - `infra/observability/prometheus.yml` scrapes FastAPI (`/metrics`), the OTEL Collector (`8889`), and both vLLM endpoints (`8001`, `8002`) so TTFT, TPOT/ITL, prefix cache hit rate, and API p95 latency all appear in one place.
  - `infra/observability/grafana/provisioning/datasources/datasources.yml` auto-connects Grafana to Prometheus on first boot with zero manual clicking.
- **Optional `app` profile:** Running `docker compose up -d` starts only backing stores + observability (ideal while iterating on Python code locally). Running `docker compose --profile app up --build` also builds and starts the containerized FastAPI gateway.

### 4. Multi-Stage Dockerfiles (`docker/`)
We created three dedicated multi-stage Dockerfiles (`api.Dockerfile`, `worker.Dockerfile`, `web.Dockerfile`):
- **Builder stage** installs compilers (`build-essential`) and compiles dependencies into an isolated virtual environment (`/opt/venv`) or Next.js build output.
- **Runtime stage** copies only the compiled artifacts into a clean slim image running as a **non-root user** (`evograph` / `nextjs`) with a built-in `HEALTHCHECK`. This minimizes image size and attack surface for AWS ECR/ECS deployment in Phase 7.

### 5. 5-Layer Automated Testing Pyramid & CI (`.github/workflows/ci.yml`)
The `tests/` folder mirrors the exact 5-layer testing pyramid from the specification:
1. `tests/unit/` — **Layer 1:** Fast unit + `Hypothesis` property-based tests (Tarjan invariants, Cypher AST rules, UoW rollback). Runs on every push/PR in GitHub Actions.
2. `tests/kernels/` — **Layer 2:** `torch.testing.assert_close` Triton kernel equivalence, 1-vs-$N$ FSDP2 loss parity, mid-epoch worker-kill DCP recovery *(Phase 5)*.
3. `tests/integration/` — **Layer 3:** Ephemeral `Testcontainers` (Neo4j, Redis, Postgres) validating FastAPI contracts and stream consumers *(Phases 3–4)*.
4. `tests/eval/` — **Layer 4:** Golden 30-paper `Ragas` multi-hop benchmark + adversarial prompt-injection regression gate *(Phase 4)*.
5. `tests/chaos/` — **Layer 5:** `Locust` load testing + fault-injection chaos middleware *(Phase 7)*.

### Phase 0 Local Environment Note
During Phase 0 verification on this machine, **Python 3.12**, **`uv`**, **`ruff`**, and **`pytest`** are active and verified. **Docker** and **Node.js** are not yet installed on `PATH`; all Docker Compose, OpenTelemetry, Prometheus, Grafana, and GitHub Actions YAML files are validated structurally by `tests/unit/test_config_and_scaffold.py`, and will be booted live as soon as Docker Desktop is available.

---

## Phase 1 Walkthrough: Typed Evolutionary Ontology, LLD/OOP Persistence & Tarjan Structural Engine

### 1. Multi-Domain Typed Evolutionary Ontology (`src/evograph/graph/ontology.py`)
Instead of untyped citation edges (`Paper A --CITES--> Paper B`), EvoGraph models intellectual evolution explicitly across three target domains (`Domain`: `mechanistic_interpretability`, `graph_ml`, `causal_ai`, plus `cross_domain`):
- **`GraphNode`**: Canonical entity (`PAPER`, `METHOD`, `CONCEPT`, `THEORY`, `CLAIM`, `CIRCUIT`, `ARCHITECTURE`, `DATASET`, `MODEL`, `TOOL`) carrying an optional dense vector `embedding`, plus Tarjan structural annotations (`is_articulation`, `component_id`).
- **`EvolutionaryEdge`**: Directional typed lineage (`EXTENDS_METHOD`, `REFUTES_CLAIM`, `ADAPTS_THEORY_FROM`, `INTRODUCES`, `USES_METHOD`, `EVALUATES_ON`, `BRIDGES_TO`, `CITES`) with deterministic canonical IDs (`source::RELATION::target`), confidence bounds `[0.0, 1.0]`, self-loop rejection, and two distinct bridge flags:
  - `is_bridge`: **Topological bridge** (Tarjan cut-edge whose removal disconnects the graph).
  - `is_cross_domain`: **Interdisciplinary transfer** (endpoints belong to different research domains).

### 2. Neo4j 5.24 Community Schema & Native Vector Index (`src/evograph/graph/schema.py`)
`Neo4jSchemaManager` generates idempotent `IF NOT EXISTS` Cypher DDL statements:
- Uniqueness constraint on `Entity.id`
- Range indexes on `domain`, `entity_type`, `is_articulation`, and `component_id` (making filtered bridge/articulation traversals fast on the Hot Path)
- **Native Vector Index** (`CREATE VECTOR INDEX ... FOR (n:Entity) ON (n.embedding)`) with cosine similarity and configurable embedding dimensions, validating the index name against a strict regex (`^[A-Za-z_][A-Za-z0-9_]*$`) to prevent Cypher injection.

### 3. LLD / OOP Persistence & Resilience Patterns
- **Repository Pattern (`src/evograph/graph/repository.py`):** Decouples business logic from Neo4j Cypher.
  - `Neo4jGraphRepository` executes strictly parameterized Cypher inside explicit transactions, whitelisting relationship type labels through the `RelationType` enum.
  - `InMemoryGraphRepository` mirrors identical semantics with copy-on-write snapshots so Layer 1 unit and Hypothesis tests run in milliseconds without requiring a database container.
- **Unit of Work (`src/evograph/graph/uow.py`):** Wraps a repository inside an atomic transaction context manager (`with uow: ... uow.commit()`). Exiting on an exception, forgetting `commit()`, or hitting a mid-commit error automatically triggers `rollback()`, leaving the committed graph state untouched.
- **Command Pattern (`src/evograph/graph/commands.py`):** Every mutation (`UpsertNodeCommand`, `DeleteNodeCommand`, `UpsertEdgeCommand`, `DeleteEdgeCommand`, `ApplyStructuralTagsCommand`) captures prior state before execution—including incident edges detached during `DeleteNodeCommand`—so `CommandManager` can execute atomic batches and perform exact `undo_last()` / `redo_last()` rollbacks for Human-in-the-Loop (HITL) audits in Phase 3.
- **Circuit Breaker (`src/evograph/graph/circuit_breaker.py`):** A thread-safe `CLOSED → OPEN → HALF_OPEN` state machine supporting both sync `call()` and async `call_async()` with an injectable clock for deterministic testing. Protects Neo4j, vLLM, and ingestion workers from cascading failures.

### 4. Iterative & Incremental Tarjan Structural Engine (`src/evograph/graph/tarjan.py`)
`TarjanStructuralEngine` identifies **articulation nodes** (foundational ideas like *Causal Abstraction* in Figure 2 of the spec) and **bridge edges** (single-point interdisciplinary transfers) in $O(V + E)$ time:
- **Iterative explicit-stack DFS:** Completely immune to Python's `RecursionError` on deep research lineage chains (verified on a 2,500-node chain).
- **Exact multigraph bridge semantics:** Tracks `parent_edge_id` rather than only parent node ID so parallel typed edges between the same pair of nodes (e.g., `EXTENDS_METHOD` + `CITES`) are never falsely flagged as bridges.
- **Incremental recomputation (`recompute_incremental`):** When Cold Path 1 commits new nodes/edges, instead of re-scanning the entire graph, it locates only the connected components touched by mutated nodes (accounting for both component merges and deletion splits), runs Tarjan solely on affected components, and preserves untouched components verbatim.

### 5. Pyramid Layer 1 Verification (`tests/unit/`)
- **`test_tarjan_properties.py` (Hypothesis):** Generates 120+ random multi-domain multigraphs per run and checks every single bridge edge and articulation node against an independent brute-force BFS connected-component oracle, plus verifies 100% exact parity between `recompute_incremental()` and full `analyze()` across random insertions and deletions.
- **`test_uow_and_commands.py` (Hypothesis + unit):** Proves `UnitOfWork` rollback leaves committed state unchanged under exceptions, uncommitted exits, explicit rollbacks, and injected commit faults; verifies Command batch atomicity, undo/redo reversibility, and sync/async Circuit Breaker transitions.

---

## Phase 2 Walkthrough: vLLM Serving Layer & Structured Decoding Engine

### 1. Why a Small/Large Cascade (`Qwen3-4B` + `Qwen3-30B-A3B` MoE)?
Running a large reasoning model for every routing check, entity match, or 1-hop Cypher query destroys latency and GPU budget. Conversely, relying solely on a 4B dense model degrades cross-domain synthesis and claim conflict arbitration.
- **Fast Path (`Qwen3-4B`, Non-Thinking mode, Multi-LoRA ready):** Handles `ROUTING`, `ENTITY_RESOLUTION`, `NL2CYPHER_1HOP`, and `TRIPLET_EXTRACTION` with low TTFT and optional domain LoRA adapter selection (`mech_interp`, `graph_ml`, `causal_ai`, `bridge_cypher`).
- **Reasoning / Escalation Tier (`Qwen3-30B-A3B` MoE — 30.5B total / 3.3B active, Thinking mode):** Directly handles `CROSS_DOMAIN_SYNTHESIS` and `CONFLICT_ARBITRATION`, and automatically acts as the fallback whenever `Qwen3-4B` returns malformed output (`StructuredOutputError`), low confidence (`< min_confidence_for_fast_path`), transient failures, or trips its `CircuitBreaker`.

### 2. Guided Decoding (`xgrammar`) & Automatic Prefix Caching (`src/evograph/serving/schemas.py`)
- **Zero-malformed JSON/Cypher:** Every structured task (`TripletExtractionOutput`, `EntityResolutionDecision`, `ClaimConflictArbitration`, `QueryComplexityRoute`, `NL2CypherOutput`, `GroundedAnswerOutput`) compiles into JSON Schema passed via `extra_body["guided_json"]` with `guided_decoding_backend="xgrammar"`, plus a read-only Cypher EBNF grammar (`READ_ONLY_CYPHER_GRAMMAR`) for constrained Cypher decoding.
- **Automatic Prefix Caching (APC) Prompt Discipline:** `STATIC_GRAPH_SCHEMA_PREFIX` holds the complete byte-identical graph schema, allowed domain names, and directional relationship ontology at the very start of every system prompt. Task-specific instructions and user context are appended strictly afterward via `build_prefix_cached_system_prompt()`, maximizing vLLM KV-cache block reuse across requests.

### 3. Reproducible vLLM Launch Configs & Track 4 Sweep Matrix (`src/evograph/serving/vllm_launch.py`)
- `VLLMServerSpec` + `build_vllm_serve_args()` deterministically compile all serving optimizations into CLI arguments: PagedAttention memory sizing, `--enable-prefix-caching`, `--kv-cache-dtype` (`fp16`/`fp8`), `--guided-decoding-backend xgrammar`, `--speculative-config` (`ngram` / `draft`), and `--enable-lora` / `--lora-modules`.
- `build_track4_sweep_configs()` generates the exact 5-configuration **Experimentation Track 4** sweep matrix ready for MLflow benchmarking (TTFT, TPOT/ITL, Throughput, Prefix Hit Rate).
- `infra/serving/vllm-compose.gpu.yml` provides a drop-in Docker Compose GPU overlay to spin up `vllm-small` (`:8001`) and `vllm-large` (`:8002`) on NVIDIA GPU hosts.

### 4. Async Client, `<think>` Separation & Streaming Telemetry (`src/evograph/serving/client.py`)
- `HttpxVLLMTransport` communicates asynchronously with vLLM's OpenAI-compatible `/v1/chat/completions` endpoint (both non-streaming and SSE streaming), classifying HTTP 429 and 5xx responses as `TransientServingError` for exponential-backoff retries wrapped inside Phase 1's `CircuitBreaker`.
- `extract_thinking_trace()` cleanly isolates Qwen3's `<think>...</think>` reasoning blocks before validating the structured JSON payload, preserving the reasoning trace for Langfuse observability.
- `stream_complete()` records exact **Time-To-First-Token (`ttft_ms`)**, **Total Latency (`total_latency_ms`)**, and **Time-Per-Output-Token (`tpot_ms`)**.

---

## Phase 3 Walkthrough: Cold Path 1 — Autonomous Agentic Ingestion Pipeline

### 1. Event-Driven Decoupling (`src/evograph/ingestion/queue.py`)
Paper uploads should never block the user query path. `IngestionStreamQueue` decouples submission from processing:
- **`RedisStreamQueue`** uses Redis Streams consumer groups (`XADD`, `XGROUP CREATE ... MKSTREAM`, `XREADGROUP`, `XACK`) so multiple ingestion workers can scale horizontally without processing the same paper twice. Unrecoverable jobs are routed to a Dead-Letter Queue (`evograph:ingestion:jobs:dlq`) and acknowledged off the main stream.
- **`InMemoryStreamQueue`** provides an identical async contract for fast, deterministic Layer 1 unit testing.

### 2. Document Parsing & Embeddings (`parser.py`, `embeddings.py`)
- **`DocumentParser` Strategy:** Supports `DoclingDocumentParser` (IBM Docling PDF-to-Markdown conversion), `MinerUDocumentParser`, and `StructuredTextParser` (deterministic heading/abstract extraction for offline tests and text corpora).
- **`EmbeddingProvider` Strategy:** Provides `CharNgramHashEmbedder` (L2-normalized word-unigram + character 3-gram hash vectors) so entity resolution and Track 5 threshold sweeps run deterministically offline while allowing drop-in swap to any dense embedding API in production.

### 3. 6-Stage Chain of Responsibility & Cyclic Agent (`stages.py`, `agent.py`, `checkpoints.py`)
Cold Path 1 runs as a checkpointed cyclic state machine (`IngestionAgent`, with `build_langgraph_workflow()` compiling into a native `langgraph.graph.StateGraph` when installed):
1. **`ParseStage`:** Converts the PDF/Markdown into a `ParsedPaper`.
2. **`TripletExtractionStage` (Cyclic Self-Correction Loop):** Calls `CascadeRouterClient` (`Qwen3-4B` + `xgrammar` `TripletExtractionOutput`). If zero entities are returned, the agent feeds corrective instructions into `state.extraction_feedback` and loops back up to `max_extraction_retries` times before failing to DLQ.
3. **`EntityResolutionStage`:** Computes cosine similarity against existing Neo4j nodes using threshold $\tau$ (default `0.85`):
   - $\text{sim} \ge \tau + 0.07$ → automatic canonical merge (preserving aliases and `source_papers`)
   - $\tau \le \text{sim} < \tau + 0.07$ → borderline match added to `pending_hitl_items`
   - $\text{sim} < \tau$ → new canonical `GraphNode`
4. **`ConflictCheckStage`:** Detects contradictory evolutionary claims against existing edges (e.g., `EXTENDS_METHOD` vs. `REFUTES_CLAIM` on the same endpoints) and escalates arbitration to `Qwen3-30B-A3B` (Thinking mode). Unresolved or low-confidence edges (`< 0.75`) are queued for HITL review.
5. **`HITLGateStage` + `PostgresCheckpointStore`:** If `pending_hitl_items` is non-empty, execution pauses cleanly with `status = AWAITING_HITL` and persists the serialized `IngestionState` into PostgreSQL (`ingestion_checkpoints` JSONB table). When a reviewer approves/rejects items via `resume_after_hitl(thread_id, decisions)`, the thread reloads from Postgres, applies decisions, and proceeds.
6. **`AtomicCommitAndTarjanStage`:** Wraps all node/edge upserts in Phase 1 `GraphCommand`s executed atomically through `CommandManager` + `UnitOfWork`, triggers **incremental Tarjan recomputation** (`TarjanStructuralEngine.recompute_incremental`) over touched nodes, and applies structural tags via `ApplyStructuralTagsCommand`—making every committed paper fully reversible via `agent.rollback_last_commit()`.

### 4. Golden 30-Paper Multi-Domain Seed Corpus & Track 5 Sweep (`seed_corpus.py`, `track5_eval.py`)
- **`build_golden_30_paper_corpus()` & `seed_golden_corpus()`:** Curates **30 landmark papers** (10 Mechanistic Interpretability, 10 GraphML, 10 Causal AI) linked by typed directional lineages (`EXTENDS_METHOD`, `REFUTES_CLAIM`, `ADAPTS_THEORY_FROM`, `BRIDGES_TO`) into a single connected multi-domain graph where `causal_abstraction` emerges as an articulation node and cross-domain bridges link all three fields. Also ships `GOLDEN_MULTIHOP_QUESTIONS` for Phase 4's Ragas CI gate.
- **`run_track5_entity_resolution_sweep()`:** Evaluates Experimentation Track 5 across $\tau \in \{0.78, 0.85, 0.92\}$ and `xgrammar` vs. raw prompting (logging Entity Precision/Recall/F1, Duplicate Node Rate, and Guardrail FPR/FNR to MLflow).
- **`tests/integration/test_cold_path_containers.py` (Pyramid Layer 3):** Uses `Testcontainers` (`Neo4jContainer`, `RedisContainer`, `PostgresContainer`) to validate real stream groups, Postgres JSONB checkpoints, and Neo4j schema + golden-corpus commits whenever Docker is running.

---

## Phase 4 Walkthrough: Hot Path — FastAPI Gateway, Dual-Level GraphRAG & Multi-Stage Guardrails

### 1. Multi-Stage Guardrails (`src/evograph/guardrails/`)
Every Hot Path request passes through three deterministic safety layers before and after generation:
- **Input Guardrails (`input_rails.py`):** Blocks prompt-injection overrides, role hijacks (`DAN` / `unrestricted`), prompt/secret exfiltration, raw Cypher write payloads, delimiter escapes (`<|im_start|>`, `[INST]`), and explicitly off-topic non-research prompts while preserving 0% false positives on Mechanistic Interpretability, GraphML, and Causal AI questions.
- **Deterministic Cypher AST / Lexer Validator (`cypher_ast.py`):** Lexes Cypher outside single/double/backtick string literals and `//` or `/*...*/` comments so attackers cannot smuggle writes via comments or trigger false positives on benign strings. Strictly bans all 18 write/DDL/admin clauses (`CREATE`, `MERGE`, `DELETE`, `DETACH`, `SET`, `REMOVE`, `DROP`, `LOAD`, etc.), semicolon multi-statement chaining, non-whitelisted `CALL` procedures (allowing only read-only vector/schema calls like `db.index.vector.queryNodes`), and unbounded `LIMIT` values.
- **Output Citation-Grounding Verifier (`grounding.py`):** Cross-checks every emitted `CitationRef` (`entity_id`, `edge_id`) against the exact retrieved subgraph and scores lexical support against node descriptions and edge evidence—penalizing and flagging any hallucinated citation for abstention.

### 2. Semantic Cache, Complexity Router & 4 Swappable Retrievers (`src/evograph/retrieval/`)
- **Semantic Cache (`semantic_cache.py`):** `RedisSemanticCache` and `InMemorySemanticCache` index recent query embeddings with TTL expiry and cosine threshold ($\ge 0.94$) to serve near-duplicate queries in sub-millisecond time while exposing hit-rate stats to Prometheus.
- **Complexity Router (`complexity_router.py`, Strategy pattern):** Classifies queries into `simple_1hop` (fast-path `Qwen3-4B`), `multi_hop`, or `cross_domain_bridge` (escalating to `Qwen3-30B-A3B` MoE). Ships both zero-latency `HeuristicComplexityRouter` and `LLMComplexityRouter` (with automatic heuristic fallback).
- **Dual-Level GraphRAG Retrievers (`retrievers.py`, Strategy pattern):** Four swappable strategies powering both **Experimentation Track 1** and the UI's **"Compare vs. Vector RAG"** toggle:
  1. `VectorOnlyRetriever` — flat top-$k$ cosine similarity over node embeddings (zero edges).
  2. `HybridRetriever` — dense vector + lexical keyword scoring with induced seed edges.
  3. `KHopSubgraphRetriever` — $k$-hop BFS expansion ($k \in \{1, 2, 3\}$).
  4. `BridgeAwareGraphRAGRetriever` — boosts Tarjan articulation nodes, stitches shortest connecting paths between multi-domain seeds, and prioritizes `is_bridge` / `is_cross_domain` edges first during BFS expansion.
- **Track 1 Ablation Evaluator (`track1_eval.py`):** Benchmarks all 6 topology variants (`vector_only`, `hybrid`, `k_hop_1..3`, `bridge_aware`) on `GOLDEN_MULTIHOP_QUESTIONS`, recording Multi-Hop Recall@$k$, Cross-Domain Recall, Ragas-compatible Faithfulness, and p95 Latency with MLflow logging.

### 3. Async FastAPI Gateway (`src/evograph/api/`)
- **`HotPathQueryService` (`service.py`):** Executes the full Hot Path sequence (`Input Guardrail → Semantic Cache → Complexity Router → Dual-Level Retriever (+ optional side-by-side Vector Baseline) → Cypher AST Validator → vLLM Cascade / Offline Grounded Synthesizer → Output Grounding Verifier → Cache Store`).
- **`create_app()` (`main.py`):** Exposes REST, WebSocket streaming, HITL queue/resume/rollback, Prometheus `/metrics`, and `/api/v1/telemetry/ablations` endpoints—plus CORS for the Phase 6 Next.js UI.

### 4. Pyramid Layer 1 & Layer 4 CI Gates (`tests/unit/`, `tests/eval/`, `.github/workflows/ci.yml`)
- **`test_guardrails_and_retrieval.py`:** Hypothesis property-based proof that every forbidden write keyword (mixed case) is deterministically blocked by `CypherASTValidator`, plus full FastAPI REST & WebSocket contract verification via `TestClient`.
- **`test_rag_and_guardrail_gates.py` (Layer 4 Blocking CI Gate):** Verifies on every PR that `BridgeAwareGraphRAGRetriever` strictly outperforms `VectorOnlyRetriever` on Multi-Hop Recall, Cross-Domain Recall, and Faithfulness (meeting $\ge 0.80$ floors), and that the 12-prompt + 9-Cypher adversarial attack suite achieves a 100% block rate with 0% false positives on Golden 30-paper queries.

---

## Phase 5 Walkthrough: Cold Path 2 — Synthetic Data, Custom Kernels, MoLE & Distributed Training

### 1. Parallel Synthetic Trajectory Generation (`src/evograph/training/synthetic_data.py`)
To adapt open-weight models (`Qwen3-4B/8B`) to reason over serialized research-evolution subgraphs and emit read-only Cypher, `generate_synthetic_trajectories()` mines multi-hop paths (1–3 hops) from the live EvoGraph repository, labels each sample with its target expert domain (`mech_interp`, `graph_ml`, `causal_ai`, or `bridge_cypher`), validates every emitted `target_cypher` against the read-only AST rail, and executes via `ray.data.from_items(...).map(...)` when Ray is installed (with a seamless local fallback for offline CI).

### 2. Accelerator & Custom Kernel Layer (`src/evograph/kernels/swiglu_triton.py`)
- **Liger Kernel Patching (`apply_liger_optimizations`):** Patches RMSNorm, RoPE, SwiGLU, and Fused Linear Cross-Entropy to slash peak activation HBM footprint during fine-tuning.
- **Custom Tiled Triton Kernel (`fused_swiglu_triton`):** Implements an authentic `@triton.jit` kernel (`fused_swiglu_fwd_kernel`) that loads `gate` and `up` blocks coalesced from HBM into on-chip SRAM, computes $\text{SiLU}(\text{gate}) \odot \text{up}$ in `fp32` inside SRAM, and writes back once—avoiding intermediate HBM round-trips. Includes `swiglu_tiled_python()` and `benchmark_swiglu_backends_torch()` for Track 2 profiling (Eager vs. `torch.compile` vs. Liger vs. Custom Triton).

### 3. Custom 4-Expert Mixture of LoRA Experts (`src/evograph/training/mole.py`)
`build_torch_mole_linear()` and `compute_topk_routing_and_aux_loss_python()` implement a from-scratch **MoLE** layer wrapping frozen base projections with 4 domain-specialized LoRA experts (`mech_interp`, `graph_ml`, `causal_ai`, `bridge_cypher`) and a learned **top-$k$ softmax router** regularized by Switch Transformer load-balancing loss:
$$\mathcal{L}_{\text{aux}} = N \sum_{i=1}^{N} f_i \cdot P_i$$
This reaches its theoretical minimum of `1.0` under uniform expert utilization and penalizes router collapse cleanly.

### 4. Distributed Training (FSDP2) & Fault-Tolerant DCP (`src/evograph/training/fsdp2_trainer.py`)
- **Strategy Pattern Sharding Configs:** `FullShardBF16Strategy` (`reshard_after_forward=True`, `bf16` params + `fp32` gradient reduce-scatter), `HybridZero2BF16Strategy` (`reshard_after_forward=False`), and `QLoRAFSDP2Strategy` (`nf4_qlora`).
- **PyTorch DCP (`DCPCheckpointManager`):** Saves/loads sharded `DTensor` checkpoints atomically and supports world-size changes after worker failures.
- **Pyramid Layer 2 (`tests/kernels/test_kernels_and_distributed.py`):** Verifies block-tiled SwiGLU equivalence across arbitrary non-multiple tail sizes via Hypothesis, MoLE aux-loss bounds, exact 1-vs-2-vs-4 worker loss/weight parity, and bit-exact mid-epoch worker-kill recovery (killing at step 3 on 4 workers and resuming seamlessly on 2 workers).

---

## Phase 6 Walkthrough: 4-Screen Interactive Next.js + Sigma.js WebGL Workspace

Located under [`web/`](web/), the frontend connects directly to the FastAPI Gateway (`http://localhost:8000`) via typed REST & WebSocket helpers ([`web/src/lib/api.ts`](web/src/lib/api.ts)):
1. **Multi-Domain Graph Explorer (`GraphExplorer.tsx`):** Dynamically mounts **Sigma.js WebGL** + **Graphology** on the client, arranging Mechanistic Interpretability, GraphML, and Causal AI in a conceptual triangle (Figure 2), scaling Tarjan **articulation nodes** larger with `★` highlights, coloring **bridge / cross-domain edges** in rose/crimson, and providing domain filter buttons, search highlighting, and a live Node & Lineage Inspector.
2. **Split-Pane Q&A (`SplitPaneQA.tsx`):** Streams responses token-by-token over `WS /api/v1/ws/query` (with automatic REST fallback), displays read-only Cypher verification, complexity router tier (`Qwen3-4B` vs `Qwen3-30B-A3B`), semantic cache hit status, grounding/citation badges, and a live **"Compare vs. Vector RAG"** toggle rendering flat Vector RAG side-by-side.
3. **Live Ingestion & HITL Queue (`IngestionHITL.tsx`):** Enqueues new papers onto Redis Streams (`POST /api/v1/ingest`), displays paused PostgreSQL HITL checkpoints (`GET /api/v1/hitl/pending`) with Approve/Reject actions, and exposes a 1-click **Undo Last Commit** rollback button backed by Phase 1's `CommandManager`.
4. **Telemetry & Ablation Dashboard (`TelemetryDashboard.tsx`):** Visualizes live Hot Path query counts, guardrail blocks, avg latency, semantic cache hit rate, and all **5 Experimentation Tracks** (Tracks 1–5) returned by `GET /api/v1/telemetry/ablations`.

---

## Phase 7 (Pre-Cloud) Walkthrough: Chaos Engineering & Load Testing (Pyramid Layer 5)

*(AWS Terraform cloud deployment is intentionally deferred per user request; local containerization, CI, and full chaos/load verification are complete.)*
- **`ChaosLLMTransport` (`src/evograph/chaos/fault_injector.py`):** Decorator injecting scheduled faults: `HTTP_429`, `WORKER_CRASH`, `TRUNCATED_JSON`, `INVALID_MUTATING_CYPHER`, and `HALLUCINATED_CITATIONS`.
- **`tests/chaos/locustfile.py`:** Production **Locust** concurrent load script driving mixed Bridge-Aware Q&A, Compare-vs-Vector-RAG, Graph Explorer, adversarial prompt probes, and `/metrics` scrapes against `http://localhost:8000`.
- **`tests/chaos/test_chaos_resilience.py` (Layer 5 Automated Suite):** Proves under injected faults and 20 concurrent queries that HTTP 429s retry transparently, truncated JSON auto-escalates to `Qwen3-30B-A3B`, mutating Cypher is 100% rejected by `CypherASTValidator`, hallucinated citations are 100% caught by `OutputGroundingVerifier`, sustained crashes trip `CircuitBreaker` `OPEN`, and mid-commit crashes leave zero graph corruption.

---

## Live End-to-End Execution Summary (Pre-Cloud Complete)

All pre-cloud components have been executed and empirically verified locally on this workstation (**Docker Desktop 29.10.1 + NVIDIA GeForce RTX 4050 Laptop GPU + PyTorch 2.7.1+cu118**). Full quantitative tables are recorded in [`EXPERIMENTS_REPORT.md`](EXPERIMENTS_REPORT.md):
- **Real arXiv Corpus:** 25 Golden-corpus PDFs downloaded & parsed (`589` pages, `1,888,249` chars).
- **Live Docker Fix Discovered & Patched:** Added `docker/mlflow.Dockerfile` installing `psycopg2-binary` onto `ghcr.io/mlflow/mlflow:v2.17.2` so `evograph-mlflow` connects cleanly to PostgreSQL `mlflow_db`. All 8 containers (`neo4j`, `redis`, `postgres`, `mlflow`, `langfuse`, `otel-collector`, `prometheus`, `grafana`) verified running and healthy.
- **Live Cold Path 1:** Real arXiv PDF (`2403.19647`) flowed through live Redis Streams → PostgreSQL HITL pause/resume → live Neo4j commit + incremental Tarjan update.
- **All 5 Experimentation Tracks Logged to Live MLflow (`http://localhost:5000`):** 22 tracked runs covering live Neo4j retrieval (`1.000` recall/faithfulness vs `0.600`/`0.360` Vector RAG), RTX 4050 CUDA kernels (`12.99M tok/s`, +56%), real RTX 4050 4-Expert MoLE fine-tuning (`0.7940` cross-domain alignment vs `0.7541` Dense LoRA, `0.9946` load-balance entropy), live HTTP/SSE vLLM cascade sweeps (`83.3%` prefix cache hit rate), and Track 5 entity resolution sweeps.
- **All 5 Testing Pyramid Layers Verified:** 53/53 tests passing (including live Testcontainers Layer 3) + 20-user live Locust load benchmark against live Neo4j/Redis/Postgres (`344` requests, `0` failures, `25.79 req/s`, `95.65%` Redis Semantic Cache hit rate).

---

## v2 Platform Upgrade Walkthrough: Natural-Language Synthesis, Dual-Level PDF Chunks, & Full-Stack Enhancements

Following live testing where offline answers previously exposed raw `source_id RELATION target_id` edge tuples, every layer of EvoGraph was upgraded end-to-end:

### 1. Natural-Language Scholarly Synthesis & Local LLM Auto-Detection
- **Fluent Markdown Prose (`src/evograph/api/service.py`):** Replaced the old edge-tuple concatenation with `_synthesize_natural_language_answer()`, rendering structured scholarly sections (`### Direct Synthesis`, `### Evolutionary Lineage & Interdisciplinary Bridges`, `### Supporting Evidence from Indexed Papers`, `### Broader Research Landscape`) using human concept names + publication years, natural English verbs instead of `ALL_CAPS` ontology labels, clickable inline `[1]` citations, real arXiv PDF excerpts, and clean calibrated abstention (`min_relevance_for_answer = 0.10`) on unanswerable queries.
- **Zero-Config Local LLM Auto-Detection (`src/evograph/serving/local_llm.py`):** `auto_detect_cascade_client()` automatically probes live vLLM (`:8001`/`:8002`) first, then local Ollama (`http://127.0.0.1:11434/v1`, e.g., `qwen3:4b`), and seamlessly falls back to the scholarly natural-language synthesizer when offline.

### 2. True Dual-Level GraphRAG: Full-Text PDF Chunks, Dense Embeddings, RRF, PPR, & Communities
- **Ontology & Schema (`ontology.py`, `schema.py`, `repository.py`):** Added `PaperChunk` and `QuantitativeClaim` models, Neo4j `(:Chunk)` uniqueness constraint + `paper_id` index + native `(:Chunk)` vector index (9 idempotent DDLs total), and native `CALL db.index.vector.queryNodes` search.
- **196 Real arXiv PDF Chunks Indexed (`scripts/ingest_pdf_chunks.py`):** Chunked all 25 downloaded arXiv PDFs into `data/experiments/pdf_chunks_index.json`, automatically hydrated at API startup.
- **Retrieval & Graph Analytics (`embeddings.py`, `communities.py`, `retrievers.py`, `nl2cypher.py`):** Added `DenseTransformerEmbedder` (`BAAI/bge-small-en-v1.5` with offline fallback), `OllamaEmbedder`, `reciprocal_rank_fusion`, `CrossEncoderReranker` (`BAAI/bge-reranker-base` with phrase/bigram/cosine fallback), bridge-weighted Personalized PageRank (`compute_personalized_pagerank`), label-propagation `detect_research_communities`, `find_shortest_lineage_path`, temporal/relation filtering (`year_min`, `year_max`, `relation_types`), and `SelfHealingNL2CypherExecutor`.

### 3. Semantic Guardrails, Sentence-Level NLI Grounding, & 60-Question Benchmark
- **Two-Tier Prompt-Injection Defense (`input_rails.py`):** Added `ClassifierPromptInjectionRail` (optional cached DeBERTa + contrastive semantic prototype classifier) catching paraphrased jailbreaks beyond regex.
- **Sentence-Level Grounding Verifier (`grounding.py`):** Upgraded `OutputGroundingVerifier.verify()` to accept `retrieved_chunks`, verify PDF passage alignment, and score every declarative sentence individually (optional cached `cross-encoder/nli-deberta-v3-small` + lexical entailment).
- **60-Question Benchmark (`seed_corpus.py`):** Added `EXPANDED_BENCHMARK_QUESTIONS` covering 1-hop, 2-hop, 3/4-hop, cross-domain bridges, temporal/thematic queries, and 10 unanswerable abstention questions.

### 4. Triton Backward / Top-$k$ MoE Kernels & 6 GB QLoRA + GRPO Alignment
- **Triton Autograd & MoE Kernels (`swiglu_triton.py`):** Added `@triton.jit` `fused_swiglu_bwd_kernel`, `fused_swiglu_autograd` (`torch.autograd.Function`), `@triton.jit` `fused_topk_moe_gating_kernel`, and FP64 `swiglu_backward_reference_python` verified against finite-difference numerical gradients.
- **GRPO Grounding Alignment (`mole_qlora_trainer.py`):** Added 6 GB RTX 4050-budgeted `QLoRAMoLETrainingConfig` (~3.3 GB estimated VRAM), `GRPORewardCalculator` (`0.45 * grounding + 0.35 * prose_fluency + 0.20 * abstention_accuracy` explicitly penalizing raw `ALL_CAPS` edge leakage), `compute_grpo_group_advantages`, and live PyTorch `run_grpo_mole_alignment_step`.

### 5. Observability, OpenAlex Enrichment, & Upgraded 4-Screen Next.js + Sigma.js UI
- **API & Observability (`main.py`, `telemetry.py`, `metadata_enrichment.py`, `docker-compose.yml`):** Added `POST /api/v1/ingest/pdf` (real PyMuPDF multipart upload), `GET /api/v1/graph/shortest-path`, `GET /api/v1/graph/communities`, temporal graph params, async `PaperMetadataEnricher` (OpenAlex + local JSON cache), `log_langfuse_trace()`, and pre-built Grafana dashboards mounted automatically into `docker-compose.yml`.
- **Upgraded Web UI (`web/src/`):**
  - `SplitPaneQA.tsx`: Renders Markdown headings/bullets/bold, clickable `[1]` inline citation chips, expandable **Citation & PDF Evidence Drawer**, publication year filters, and an abstention test button.
  - `GraphExplorer.tsx`: Adds **Timeline Year Slider (1995–2026)**, **Relation-Type Filter Chips**, **Shortest-Path Bridge Finder** (highlighting shortest path in gold on Sigma.js WebGL), **Triangle vs. Radial Hub layout toggle**, and interactive **Research Communities** cards.
  - `IngestionHITL.tsx`: Adds **drag-and-drop `.pdf` upload** to `POST /api/v1/ingest/pdf` plus a live **6-Stage Cold Path 1 Pipeline Stepper**.

---

## v3 Polish & Live End-to-End Pipeline Walkthrough

- **Layout-Aware PDF Cleaning & Quantitative Claims (`src/evograph/ingestion/pdf_cleaner.py`, `scripts/ingest_pdf_chunks.py`):** Strips arXiv watermarks, author email blocks, figure-axis numeric dumps, and hyphenated line breaks (`poten- tial` → `potential`), detects canonical paper sections (`Abstract`, `Method`, `Experiments`, etc.), and extracts structured `QuantitativeClaim` records alongside curated `GOLDEN_QUANTITATIVE_CLAIMS`.
- **Empirical Comparison Tables & Live SSE Streaming (`src/evograph/api/service.py`, `src/evograph/serving/client.py`):** Automatically renders Markdown `### Empirical & Quantitative Comparison` tables when retrieved entities have quantitative benchmarks, and streams live token deltas via `CascadeRouterClient.stream_tokens()` when Ollama/vLLM is active.
- **Auto-Detected Local Mode + Background Ingestion Worker (`src/evograph/api/main.py`):** Enables Ollama/vLLM + cached BGE neural embedder auto-detection in Mode A as well as Mode B, runs a FastAPI `lifespan` background queue worker (plus `POST /api/v1/ingest/process-now`) so drag-and-drop PDFs immediately commit nodes, chunks, and claims, and exposes live telemetry on `GET /api/v1/status`.
- **60-Question Blocking Layer 4 CI Gate & Ollama `Modelfile` Export (`tests/eval/test_rag_and_guardrail_gates.py`, `src/evograph/training/mole_qlora_trainer.py`):** Blocks PRs on raw `ALL_CAPS` relation leakage or $<90\%$ grounding/abstention across all 60 benchmark questions, and adds `build_qlora_peft_recipe()` + `export_ollama_modelfile()`.
- **Web UI Research Ergonomics (`web/src/`):** Adds the top **Live Runtime Status Bar**, Markdown table rendering, `localStorage` **Recent Queries**, one-click **Markdown & BibTeX Citation Export**, **"Ask EvoGraph →"** / **"Ask About This Path →"** buttons in `GraphExplorer`, and **"Process Queued Jobs Now"** in `IngestionHITL`.

---

## v4 Interactive Research, ML Scripts, Security & Full-Stack CI Walkthrough

- **Multi-Turn Conversational Q&A (`src/evograph/api/service.py`, `web/src/components/SplitPaneQA.tsx`):** Added `ConversationTurn` history + `rewrite_followup_query()` coreference expansion so follow-up questions (*"And how did DIR-GNN improve on that?"*) inherit entity anchors from prior turns, display an inline **Coreference Expanded** pill, and let users reset via **New Thread**.
- **Interactive Tarjan "What-If Articulation Removal" (`src/evograph/retrieval/communities.py`, `web/src/components/GraphExplorer.tsx`):** Added `simulate_articulation_removal()` + `GET /api/v1/graph/articulation-impact` and a **Simulate Removal** button in the Node Inspector that visually dims the removed hub, highlights severed cross-domain bridges in crimson, and colors newly disconnected research islands distinctly.
- **Live 60-Question Eval Runner & Visual Charts (`src/evograph/api/main.py`, `web/src/components/TelemetryDashboard.tsx`):** Added `POST /api/v1/eval/benchmark60` + 1-click **Run Live 60-Question Benchmark** button, category pass-rate bars, Track 1 grouped comparison bars, and persisted `data/experiments/*.json` discovery.
- **End-to-End 25-PDF Extraction & 4-Bit QLoRA Scripts (`scripts/extract_corpus_to_graph.py`, `scripts/train_qlora_mole.py`):** Added runnable scripts for full-corpus extraction (Ollama `qwen3:4b` or offline heuristic) and 6 GB RTX 4050 4-bit NF4 QLoRA + MoLE GRPO fine-tuning with automatic Ollama `Modelfile` export.
- **API Gateway Hardening (`src/evograph/api/security.py`, `src/evograph/api/main.py`):** Added optional `EVOGRAPH_API_KEY` (`X-API-Key` / `Authorization: Bearer`) enforcement on mutating/admin routes, sliding-window per-IP rate limiting (`429` + `X-RateLimit-*` headers), and a `25 MiB` max PDF upload guard (`413`).
- **Frontend Vitest Suite & Full-Stack CI (`web/src/lib/markdown.ts`, `web/src/lib/__tests__/markdown.test.ts`, `.github/workflows/ci.yml`):** Extracted testable Markdown/table/BibTeX helpers verified by Vitest and expanded GitHub Actions CI to run Python Layers 1/2/4/5, Node 20 `typecheck` + `vitest` + `next build`, and `docker compose config --quiet`.

---

## Live Docker Full-Stack Activation (Zero-Fallback Mode)

- **Native Neo4j `:Claim` Persistence & Auto-Seeding (`src/evograph/graph/repository.py`, `src/evograph/api/main.py`):** Implemented full Cypher `upsert_claim` / `list_claims` on `Neo4jGraphRepository` (`MERGE (cl:Claim ...)-[:HAS_CLAIM]`) and idempotent startup hydration of all curated `GOLDEN_QUANTITATIVE_CLAIMS` alongside PDF-extracted claims.
- **Real PyMuPDF inside Docker (`docker/api.Dockerfile`):** Installs `pymupdf` in its own cached builder layer so drag-and-drop PDF ingestion uses full layout-aware PyMuPDF extraction inside `evograph-api`.
- **Live Host Ollama LLM + 1024-Dim Neural Embeddings (`src/evograph/api/main.py`, `src/evograph/ingestion/embeddings.py`, `scripts/reembed_live_neo4j.py`, `docker-compose.yml`):** Connects `evograph-api` to host Ollama via `http://host.docker.internal:11434` (`qwen3:4b` for generative synthesis and `mxbai-embed-large` for 1024-dim neural embeddings matching Neo4j's native HNSW vector indexes), and provides `scripts/reembed_live_neo4j.py` to align all stored `:Entity` and `:Chunk` vectors to the active neural embedder.
- **Headless Langfuse + OpenTelemetry Tracing (`src/evograph/telemetry.py`, `docker-compose.yml`):** Auto-provisions local Langfuse organization/project/API keys on first boot (`admin@evograph.local` / `evograph_dev_password`) and enables OTLP + Langfuse trace export from `evograph-api` out of the box.
- **Full Non-Simulated Hardware Benchmarks & Live GPU Defect Fixes (`scripts/run_real_benchmarks.py`, `scripts/run_real_triton_and_fsdp2.py`, `src/evograph/kernels/swiglu_triton.py`, `src/evograph/retrieval/retrievers.py`, `src/evograph/api/service.py`):** Replaced all prior hash/mock simulations with live RTX 4050 GPU & Docker benchmarks (`EXPERIMENTS_REPORT.md`, `data/experiments/live_benchmarks_exact.json`). Compiled authentic Triton 3.3.1 `@triton.jit` SwiGLU forward and forward+backward autograd kernels on Ada SM 8.9 (**1.70×–1.71× speedup**, **14.17M / 5.18M tok/s**, **33.3% / 20.0% HBM reduction**), verified real multi-process PyTorch FSDP2 (`fully_shard` `DTensor` `4.00×` sharding) and real PyTorch DCP (`4 → 2` `.distcp` resharding at **`7.451e-09`** max weight diff & **`0.000e+00`** loss diff), trained live 4-bit NF4 QLoRA on RTX 4050 (`loss 2.340 → 0.7302` at `1,954.72 MB` peak VRAM), and fixed live 60-Q GPU defects (enum leakage `19 → 0`, abstention `0% → 70%`, mean grounding `0.8696 → 0.9046`).

---

## v5 Rigorous Scientific & Engineering Audit Upgrades

Following a 15-point scientific and systems audit, every core claim, baseline, and safety boundary was upgraded and re-measured with 95% bootstrap CIs / 5-seed statistics (`EXPERIMENTS_REPORT.md`):
- **Stateful $O(|V_{\text{affected}}| + |E_{\text{affected}}|)$ Tarjan Engine (`src/evograph/graph/tarjan.py`, `scripts/run_tarjan_scaling.py`):** Added `IncrementalTarjanIndex` with in-place adjacency + component inverted index and `update_delta()`, scaling from **`71.3×`** speedup at `10k` nodes to **`1,026.0×`** at `100k` nodes (`442.72 ms` full → `0.431 ms` incremental) with 100% exact parity verified by 40-example Hypothesis tests.
- **Equal-Budget 150-Q Evaluation & Honest Verifier (`src/evograph/retrieval/track1_eval.py`, `scripts/run_rigorous_retrieval_eval.py`):** Replaced the recall-derived faithfulness proxy with real `OutputGroundingVerifier` (`DeBERTa-v3 NLI`), evaluated all 4 retrievers under equal node budgets $B \in \{4, 8, 12\}$ across `150` questions (`70` 3–5 hop cross-domain), and swept a fresh `100`-question held-out abstention set (`50` answerable + `50` unanswerable incl. `25` near-domain ML traps, reaching **`96.0%`** abstention at **`100.0%`** coverage at $\tau=0.30$).
- **Semantic Cache Safety & Indirect PDF-Chunk Injection Defense (`src/evograph/retrieval/semantic_cache.py`, `src/evograph/guardrails/input_rails.py`, `src/evograph/api/service.py`):** Added filter-scoped cache keys + directional order-conflict checks (`"Does X extend Y?"` vs. `"Does Y extend X?"`), added retrieved-chunk indirect injection quarantine (`filter_retrieved_chunks()`), and benchmarked on public `deepset/prompt-injections` (`n=662`, `96.4%` precision, `1.0%` FPR).
- **Parameter-Matched MoLE, `torch.compile` Baseline, Held-Out QLoRA + Live TRL `GRPOTrainer`, & Docker `vLLM` vs. Ollama (`scripts/run_mole_and_torch_compile_ablation.py`, `scripts/run_qlora_eval_and_grpo.py`, `scripts/run_vllm_vs_ollama_docker.py`):** Candidly falsified MoLE routing advantage at small `N=113` scale when parameter-matched (`r=66` dense LoRA `0.8872` vs. learned Top-2 `0.8635`), benchmarked custom Triton against `torch.compile` Inductor (`1.37×` faster fwd, `0.999×` fwd+bwd parity), ran 80/20 held-out Base → QLoRA SFT → 60-step live TRL `GRPOTrainer` (`reward 0.7324 → 0.8689 → 0.8793`, inline `[1]` `8.7% → 95.7% → 100.0%`), benchmarked live Docker `vllm/vllm-openai` vs. Ollama (`896.9` vs. `257.1 tok/s` and `16.3×` lower TTFT at `C=8`), and executed matched `15u × 60s` Cold/Warm Locust load tests with `asyncio.to_thread()` on `/api/v1/graph`.

---

## v6 Second-Audit Research & Systems Closure (Tiers 1–6)

- **Tier 1 (Methodological Rigor):** Benchmarked `IncrementalTarjanIndex` on connected Barabási–Albert (`0.76–0.81×` giant-component boundary) and 50k multi-community graphs with merge edits (`1,040×` at $|V_{\text{comp}}|=50$ → `3.7×` at $15\text{k}$); added 5,000-resample paired bootstrap + Holm–Bonferroni correction; unified `compute_relevance_abstention_score()` across `service.py` and disjoint cal/test AURC (`0.1534` matching oracle); switched GPU kernel benchmarks to `triton.testing.do_bench` with 5 interleaved repeats, clock logging (`2370 MHz`), and `TORCH_LOGS="output_code"` inspection.
- **Tier 2 (Public Multi-Hop & Prior GraphRAG Baselines):** Added `BM25DenseRRFRetriever`, `HippoRAGStylePPRRetriever`, and `LightRAGStyleDualRetriever` (`src/evograph/retrieval/baselines.py`) and evaluated across `HotpotQA`, `2WikiMultiHopQA`, and `MuSiQue` (`n=200` each, `6,360` pooled Wikipedia articles), plus dev/test hyperparameter freezing, leave-one-out component ablations, 40 text-derived questions with calibrated `qwen2.5:7b` judge, 100-row human labeling export + `scripts/compute_cohens_kappa.py`, and a 50-failure error taxonomy (`64%` budget truncation, `24%` missed hop).
- **Tier 3 (Auto-Built Graph):** Evaluated `qwen2.5:7b` 3× self-consistent Method+Related-Work extraction on 5-paper and 15-paper gold sets and built a **300-paper purely auto-extracted OpenAlex citation/concept graph** (`445` nodes, `2,258` real edges) where `evograph_bridge_aware` beat `hipporag_ppr` by **`+13.82 pp` (`p_holm=0.0006`)** and **`65.0%` vs. `26.7%` All-Path Hit**.
- **Tier 4 (Paper-Disjoint RLVR: SFT vs. DPO vs. GRPO):** Trained on 440 paper-disjoint trajectories (6 unseen entities/papers, `n=48` test) with DeBERTa-NLI + cited-ID + repetition + EOS reward (`max_len=160`, `clipped_ratio=0.00`); on-policy GRPO beat offline DPO on 5/6 independent metrics (`p_holm=0.0048`) and cut repetition `-61%` vs. SFT.
- **Tier 5 (Deeper Systems):** Implemented **Fused RMSNorm + Residual Add** Triton kernel (`src/evograph/kernels/rmsnorm_triton.py`, `5.10×` fwd, `87.9%` of RTX 4050 192 GB/s peak), **Andersen–Chung–Lang (ACL) local push PPR** (`compute_local_ppr_acl`, `550.5×` on 100k connected BA), and closed the serving bottleneck (`scripts/bge_embed_sidecar.py` + `OllamaEmbedder` keep-alive LRU pool + `asyncio.to_thread()` + Docker vLLM), cutting matched `15u × 60s` Locust p95 **`41.8×`** (`46,000 → 1,100 ms`) and boosting throughput **`8.4–12.6×`**.
- **Tier 6 (Reproducibility & Write-Up):** Added `Makefile` + `scripts/reproduce_all.py`, rewrote `README.md` around headline results + negative results + limitations, and authored workshop-style [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md).

---
*(Cloud deployment via `infra/terraform/` remains intentionally excluded per user request.)*

---

## Phase 15 — Audit 3: Deconfounded Baselines, Non-Circular Graph Eval, Two-Stage Triton Kernel, Independent RoBERTa RLVR, & Matched-3B Serving Ablation

- **Vectorized `scipy.sparse` CSR PPR Baseline (`scripts/run_audit3_ppr_vs_scipy.py`):** Replaced the unvectorized pure-Python global PPR baseline with C-backed `scipy.sparse.csr_matrix` power iteration (`20` iters) on connected Barabási–Albert graphs (`10k–100k`). ACL local push stays flat (`~4.6–6.9 ms`, touching `0.51%` = `506` nodes at `100k`), crossing over `scipy.sparse` around `N ≈ 50k` to **`4.42×` faster at `100k`** (`6.45 ms` vs `28.47 ms`, `0.80–0.95` Top-20 overlap).
- **Persistent Two-Stage SRAM Reduction for RMSNorm+Residual Backward (`src/evograph/kernels/rmsnorm_triton.py`):** Eliminated the `64 MB` `[8192, 2048]` FP32 `dw_partial` HBM buffer and `dx.clone()` using `64` persistent grid-strided thread blocks accumulating `dw` in FP32 registers (`512 KB` HBM write, `128×` smaller). Cut FWD+BWD `-29.4%` (`2.72 → 1.921 ms`, `81.9%` of RTX 4050 `192 GB/s` peak), beating `torch.compile` Inductor (`2.220 ms`, `70.9%` peak) by **`15.6%`** (`1.156×`) with exact `assert_close` parity.
- **Non-Circular 300-Paper Ablation & Degree-1 Pendant Bridge Test (`scripts/run_audit3_noncircular_graph_and_pendant.py`):** Proved path stitching drove `+10.6 pp` of the two-endpoint BFS gain on the 300-paper OpenAlex graph (only `2` Tarjan bridges, both pendants) while hurting `-5.0 pp` on title-free abstract synthesis (`0.633` vs `0.683` without stitching). Measured `83.3–91.8%` degree-1 pendant bridge fractions across pooled HotpotQA/2Wiki/MuSiQue; removing pendant weighting + stitching flipped MuSiQue to the highest score (`0.556` @ `B=5`, `0.661` @ `B=10`). Added a separate public 50-failure taxonomy (`50%` budget truncation, `38%` missing mention edge, `6%` wrong seed, `6%` missed hop).
- **Truly Independent RLVR Eval, Cluster Bootstrap & On-Policy Tuned DPO (`scripts/run_audit3_rlvr_independent_and_dpo.py`):** Switched independent NLI evaluation from DeBERTa-small (used inside GRPO's reward) to unseen **`FacebookAI/roberta-large-mnli`** (`355M`), upgraded judge to a strict continuous `1–5` `qwen2.5:7b` rubric, applied paper-level cluster bootstrap across unseen paper clusters, and fixed DPO collapse via on-policy SFT-sampled preference pairs + `lr=1e-5` + validation $\beta$-sweep ($\beta=0.5$: `0.793` NLI, `97.9%` EOS).
- **Controlled 4-Way Matched-3B Serving Ablation & Live `0.5B` vs `3B-AWQ` Quality (`scripts/run_audit3_serving_ablation_3b.py`, `src/evograph/serving/local_llm.py`, `src/evograph/api/service.py`):** Fixed `vLLM` `max_tokens<=512` + unified fluent mode (zero HTTP 400s), isolated embedding decoupling alone at matched 3B (`1.70 → 5.65 req/s` warm, `370 ms` cache-hit p50, uncached miss still `43 s`), isolated Docker vLLM `Qwen2.5-3B-Instruct-AWQ` continuous batching (`2.7×` cold RPS, `1.7–2.5×` lower miss tails), and quantified the `0.5B` vs `3B-AWQ` quality gap (`10.0%` vs `30.0%` strict $\ge 4$ judge pass across `40/40` live answers).
- **Raw Artifact Auditability & Unified Docs:** Updated `.gitignore` to commit `data/experiments/*.json` and `human_eval_labeling_sheet.csv`, consolidated `EXPERIMENTS_REPORT.md` as a single non-contradictory report, and renamed `"Distributed Inference"` → `"Production Serving"`.

---

## Phase 16 — Audit 4: Query-Type Regime Router, Public Entity Co-Mention Repair, RLVR Per-Paper Breakdown, & Config C CPU-Core Pinning

- **Query-Type Regime Router (`src/evograph/retrieval/retrievers.py`, `scripts/run_audit4_router_and_entity_edges.py`):** Added `QueryRegime`, `compute_seed_confidence()`, and `classify_query_regime()` with subsumed-title deduplication (so a concept substring inside a full paper title is not double-counted as a second endpoint). Tuned $\tau_{\text{seed}}^* = 0.80$ strictly on a `30%` stratified dev split (`84` queries); on the `70%` held-out test split (`n=196`), `evograph_routed` reached **`0.709` 3-suite macro Recall@8** (`0.857` two-endpoint, `0.662` single-endpoint citations, `0.607` title-free synthesis), beating `evograph_full` (`+11.9 pp`), `lightrag_dual` (`+15.4 pp`), `hipporag_ppr` (`+19.3 pp`), and `bm25_dense_rrf` (`+29.4 pp`, all `p_holm < 0.01`). Without re-tuning $\tau^*$, it matched LightRAG on 2Wiki `B=5` (`0.895`) and achieved top Recall@10 on 2Wiki (`0.986`) and MuSiQue (`0.665`).
- **Entity Co-Mention & Alias Edge Repair (`scripts/run_audit4_router_and_entity_edges.py`):** Cut isolated Wikipedia passages `30–41%` and reduced `missing_mention_edge` in the public 50-failure audit from `40% → 36%` (`34%` at `df<=6`), lifting MuSiQue `B=10` (`0.686` at `df<=3`), while candidly confirming that surface co-mentions dilute tight `B=5` precision on distractor-dense 2-hop datasets (HotpotQA / 2Wiki).
- **RLVR Per-Paper Reporting & `3B` vs `0.5B` Fisher Exact (`scripts/run_audit4_rlvr_per_paper.py`):** Confirmed QLoRA SFT improved RoBERTa-Large-MNLI (`+52` to `+67 pp`), repetition, and EOS (`0% → 100%`) on **all 4/4 held-out test papers** (`acdc`, `das`, `dir_gnn`, `sparse_feature_circuits`), fixed the `6 → 4` paper docstring, and computed Fisher exact `p = 0.048` (`12/40` vs `4/40` strict $\ge 4$ quality, labeled suggestive).
- **Config C CPU-Core Pinning (`scripts/run_audit4_config_c_pinned.py`):** Pinning Docker vLLM `3B-AWQ` to `--cpus=4` and host BGE sidecar / FastAPI to separate core affinity masks (`0xF0`, `0xF00`) slashed Config C warm `[cache_hit]` p50 **`11.4×` (`3,300 → 290 ms`)**, `/api/v1/graph` p50 **`13.0×` (`1,300 → 100 ms`)**, warm `[compare_miss]` p95 to **`9,700 ms`** (`3.3×` faster than Config B `32,000 ms`, `4.7×` faster than Config A `46,000 ms`), and lifted warm RPS to **`7.96 req/s`** (`0/476` failures).
