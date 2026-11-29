# EvoGraph — Phase-Wise Implementation Roadmap

> **Source Specification:** `EvoGraph Project Specification.pdf`
> **Scope:** End-to-end implementation plan organized strictly by dependency-ordered phases (no time commitments).

---

## Phase 0: Repository Scaffold, Local Infrastructure & Observability Spine

**Objective:** Establish a clean monorepo structure, reproducible containerized local infrastructure, and telemetry plumbing before writing domain logic.

**Deliverables:**
- Monorepo layout separating backend services (`api/`, `ingestion/`, `graph/`, `retrieval/`, `guardrails/`, `training/`, `kernels/`), frontend (`web/`), infrastructure (`infra/terraform/`, `docker/`), and test suites (`tests/`).
- Modern Python packaging (`pyproject.toml`) with isolated dependency groups (`core`, `ingestion`, `serving`, `train`, `eval`, `dev`) and `.env.example` for Neo4j, Redis, PostgreSQL, vLLM, MLflow, Langfuse, and AWS S3.
- Multi-stage Dockerfiles and `docker-compose.yml` bringing up local services:
  - **Neo4j** (graph store + native vector index)
  - **Redis** (semantic cache + Redis Streams)
  - **PostgreSQL** (LangGraph state checkpoints + HITL/audit state)
  - **MLflow** (experiment tracking & model registry)
  - **Observability stack:** OpenTelemetry Collector, Langfuse, Prometheus, and Grafana.
- Initial GitHub Actions workflow for formatting, linting, typing, and unit test execution.

**Exit Criteria:**
- `docker compose up` starts all stateful backing stores and observability dashboards cleanly with health checks passing.

---

## Phase 1: Typed Evolutionary Ontology, Neo4j Data Layer & Tarjan Structural Engine

**Objective:** Build the multi-domain knowledge graph schema, atomic persistence patterns, and structural graph analytics core.

**Deliverables:**
- **Multi-Domain Typed Ontology** covering **Mechanistic Interpretability**, **GraphML**, and **Causal AI**:
  - Pydantic v2 schemas for nodes (papers, methods, concepts, claims, datasets/models, domain tags, articulation flags) and directional evolutionary edges (`EXTENDS_METHOD`, `REFUTES_CLAIM`, `ADAPTS_THEORY_FROM`, plus bridge tags).
- **Neo4j Schema & Native Vector Index:** Constraints, property indexes, and native vector index provisioning scripts.
- **LLD / OOP Core Abstractions:**
  - **Repository + Unit of Work** for atomic Neo4j transactions with deterministic rollback on failure.
  - **Command + Circuit Breaker** interfaces for reversible graph mutations and downstream failure protection.
- **Tarjan Structural Engine:**
  - Implementation of Tarjan's algorithm to detect and tag **articulation nodes** (foundational ideas) and **bridge edges** (interdisciplinary transfers), with support for full and incremental recomputation after graph commits.

**Testing & Verification (Pyramid Layer 1):**
- `pytest` + `Hypothesis` property-based test suites verifying:
  - Tarjan bridge and articulation-node invariants across randomized and synthetic multi-domain graphs.
  - Unit of Work atomicity and rollback guarantees on mid-transaction faults.
  - Command undo/redo reversibility.

---

## Phase 2: vLLM Serving Layer & Structured Decoding Engine

**Objective:** Stand up the dual-model LLM inference tier with grammar-constrained outputs and serving optimizations required by both hot and cold paths.

**Deliverables:**
- **Small/Large Cascade Serving (`vLLM`):**
  - **Fast-path model:** `Qwen3-4B` (Non-Thinking mode) for routing, entity resolution, 1-hop NL2Cypher, and initial triplet extraction.
  - **Reasoning/escalation model:** `Qwen3-30B-A3B` MoE (30.5B total / 3.3B active, Thinking mode) for cross-domain bridge synthesis, claim conflict arbitration, and fallback escalation.
- **vLLM Inference Optimizations:**
  - PagedAttention memory tuning and KV-cache configuration (`fp16` / `fp8`).
  - Automatic Prefix Caching enabled for static graph schemas and system prompts.
  - Guided Decoding (`xgrammar`) enforcing 100% schema-valid JSON triplets and Cypher outputs.
  - Speculative Decoding (`ngram` / draft-model speculation) and Multi-LoRA adapter serving configuration.
- **Async Inference Client:** Unified gateway client wrapping vLLM endpoints with circuit breakers, timeouts, and structured telemetry hooks.

**Exit Criteria:**
- Both `Qwen3-4B` and `Qwen3-30B-A3B` serve schema-valid JSON and Cypher via `xgrammar` with prefix caching and latency metrics exported to Prometheus.

---

## Phase 3: Cold Path 1 — Autonomous Agentic Ingestion Pipeline

**Objective:** Implement the asynchronous, checkpointed, human-in-the-loop agentic ingestion pipeline and populate the multi-domain seed graph.

**Deliverables:**
- **Event-Driven Queue:** Redis Streams producer/consumer group for paper ingestion jobs with dead-letter handling.
- **LangGraph Cyclic State Machine** (backed by **PostgreSQL checkpoints**) structured via **Chain of Responsibility**:
  1. **Document Parsing:** `Docling` / `MinerU` structured PDF parsing (sections, equations, tables, citations).
  2. **Structured Triplet Extraction:** `Qwen3-4B` + `xgrammar` extracting typed entities and directional evolutionary relations.
  3. **Entity Resolution:** Cosine-similarity matching against existing Neo4j nodes with configurable threshold $\tau$.
  4. **Conflict Detection & Arbitration:** Detecting contradictory claims (`REFUTES_CLAIM` / conflicting edges) and escalating arbitration to `Qwen3-30B-A3B` (Thinking mode).
  5. **Human-in-the-Loop (HITL) Gate:** Checkpoint-paused review queue for ambiguous merges, low-confidence edges, and unresolved conflicts, using reversible **Command** objects.
  6. **Atomic Commit & Structural Update:** Neo4j **Unit of Work** commit followed by incremental **Tarjan** bridge/articulation recomputation.
- **Seed Corpus & Benchmark Creation:** Curate and ingest the **Golden 30-Paper Multi-Domain Benchmark Corpus** across Mechanistic Interpretability, GraphML, and Causal AI.

**Experimentation & Verification:**
- **Experimentation Track 5 (Extraction & Rails):** Sweep entity-resolution cosine threshold $\tau \in \{0.78, 0.85, 0.92\}$ and compare `xgrammar` vs. raw prompting; log Entity Precision/Recall, Duplicate Node Rate, and Guardrail FPR/FNR to MLflow.
- **Pyramid Layer 3 (Partial):** Testcontainers validation of Redis Streams consumption, PostgreSQL checkpoint persistence/resume, and atomic Neo4j commits.

---

## Phase 4: Hot Path — FastAPI Gateway, Dual-Level GraphRAG & Multi-Stage Guardrails

**Objective:** Deliver the low-latency query, retrieval, guardrail, and streaming API path with full observability and automated evaluation gates.

**Deliverables:**
- **Input Guardrails:** Prompt-injection detection and domain/topic scoping rails.
- **Redis Semantic Cache:** Embedding-indexed query cache minimizing redundant graph/LLM calls.
- **Complexity Router (`Strategy` pattern):** Classifies query hop depth and cross-domain complexity to route between `Qwen3-4B` fast-path and `Qwen3-30B-A3B` escalation.
- **Dual-Level GraphRAG Retriever (`Strategy` pattern):** Swappable retrieval strategies over Neo4j:
  - Vector-Only baseline (for ablation & UI comparison toggle)
  - Hybrid (vector + keyword/metadata)
  - $k$-Hop Subgraph ($k \in \{1, 2, 3\}$)
  - **Bridge-Aware GraphRAG** (Neo4j Native Vector + Bridge/Articulation-aware Cypher traversal)
- **Deterministic Cypher AST Validator:** Strictly enforces read-only Cypher queries on the hot path (blocking mutating clauses, schema changes, and injection patterns).
- **Output Grounding Guardrails:** Citation-grounding verifier checking every generated claim against retrieved graph nodes/edges.
- **Async FastAPI Gateway:** REST + WebSocket streaming query endpoints, graph exploration endpoints, ingestion submission endpoints, and HITL approval/rollback endpoints.
- **End-to-End Observability:** OpenTelemetry distributed traces, Langfuse prompt/span tracing, and Prometheus/Grafana service dashboards.

**Testing, Gates & Experimentation:**
- **Pyramid Layer 1:** `Hypothesis` property-based tests for Cypher AST validator read-only guarantees.
- **Pyramid Layer 3:** Full **Testcontainers** integration & contract suite spinning up ephemeral Neo4j, Redis, and PostgreSQL containers to test all FastAPI endpoints and stream consumers.
- **Pyramid Layer 4 (CI Gates):** Automated **Ragas** evaluation on the Golden 30-paper multi-hop benchmark + adversarial prompt-injection test suite integrated as blocking PR gates.
- **Experimentation Track 1 (Retrieval & Topology):** Sweep Vector-Only vs. Hybrid vs. $k$-Hop ($k \in \{1, 2, 3\}$) vs. Bridge-Aware GraphRAG; track Multi-hop Recall@$k$, Ragas Faithfulness, and p95 Latency in MLflow.
- **Experimentation Track 4 (vLLM Serving):** Sweep Prefix Caching (on/off), KV-Cache (`fp16`/`fp8`), Speculative Decoding (`ngram` vs. off), and Multi-LoRA; track TTFT, TPOT/ITL, Throughput (req/s), and Prefix Hit Rate in MLflow.

---

## Phase 5: Cold Path 2 — Synthetic Data, Custom Kernels, MoLE & Distributed Training

**Objective:** Build the distributed model adaptation pipeline combining Ray Data, custom Triton/Liger kernels, Mixture of LoRA Experts (MoLE), PyTorch FSDP2, and fault-tolerant checkpointing.

**Deliverables:**
- **Synthetic Trajectory Generation (`Ray Data`):** Parallel generation of multi-hop reasoning, cross-domain bridge synthesis, and NL2Cypher training trajectories grounded in the live Neo4j graph.
- **Accelerator & Custom Kernel Layer:**
  - Integrate **Liger Kernel** (Fused Linear Cross-Entropy, RMSNorm, RoPE, SwiGLU).
  - Implement a **Custom Triton Kernel** (fused SwiGLU or top-$k$ MoE gating) optimizing HBM vs. SRAM tiling, benchmarked against PyTorch eager and `torch.compile` using the PyTorch Memory Profiler.
  - Support NF4/FP8 quantization workflows.
- **Custom Mixture of LoRA Experts (`MoLE`):**
  - Adapt `Qwen3-4B`/`8B` with 4 specialized domain experts (**Mech Interp**, **GraphML**, **Causal AI**, **Bridge/Cypher**) and a learned top-$k$ router with auxiliary load-balancing loss.
- **Distributed Training & Fault Tolerance (`Ray Train` + `PyTorch FSDP2`):**
  - `fully_shard` (DTensor) with `bf16` parameters + `fp32` gradient reduce-scatter, using **Strategy** configs for sharding/precision ablations (`reshard_after_forward` True/False, QLoRA vs. BF16 FSDP2).
  - **PyTorch DCP** (Distributed Checkpoint) saving fault-tolerant checkpoints to **AWS S3**.
  - Register trained LoRA/MoLE/quantized artifacts in **MLflow Registry** and promote to **vLLM Multi-LoRA / Quantized Serving**.

**Testing & Experimentation:**
- **Pyramid Layer 2 (Kernel & Distributed Correctness):**
  - `torch.testing.assert_close` numerical equivalence tests for the custom Triton kernel.
  - 1-vs-$N$ worker FSDP2 loss parity verification.
  - Mid-epoch worker-kill fault injection verifying lossless **PyTorch DCP** checkpoint recovery.
- **Experimentation Track 2 (Kernels & FSDP2):** Sweep Eager vs. `torch.compile` vs. Liger Kernel vs. Custom Triton, `reshard_after_forward` (True/False), and QLoRA vs. BF16 FSDP2; log Tokens/sec, Peak HBM VRAM, and Loss Parity in MLflow.
- **Experimentation Track 3 (MoE & Routing):** Compare Dense `Qwen3-4B` vs. Custom MoLE (4 experts) vs. `Qwen3-30B-A3B` Cascade; log Cross-Domain Synthesis Score, Expert Load Balance, and Cost/Query in MLflow.

---

## Phase 6: Interactive Demo Application (Next.js + Sigma.js WebGL)

**Objective:** Deliver the 4-screen full-stack web workspace exposing graph exploration, comparative Q&A, live HITL ingestion, and live telemetry/ablations.

**Deliverables:**
- **Next.js + TypeScript + Sigma.js WebGL Frontend** implementing all 4 screens:
  1. **Multi-Domain Graph Explorer:** WebGL graph canvas coloring Mechanistic Interpretability, GraphML, and Causal AI clusters, highlighting Tarjan **articulation nodes**, **bridge edges**, and typed evolutionary lineages with interactive filtering.
  2. **Split-Pane Q&A Workspace:** WebSocket-streamed answers alongside the retrieved subgraph and citation-grounding badges, with a live **"Compare vs. Vector RAG"** side-by-side toggle.
  3. **Live Ingestion & Human-in-the-Loop Queue:** PDF upload trigger, real-time LangGraph pipeline stage tracker, and HITL approval/rejection/rollback UI for entity merges and claim conflicts.
  4. **Telemetry & Ablation Dashboard:** Embedded live operational metrics (latency, cache/prefix hit rates, guardrail stats) alongside MLflow ablation comparison charts across Tracks 1–5.

**Exit Criteria:**
- End-to-end user flows work against the local Docker Compose stack: uploading a paper, reviewing a HITL conflict, seeing new bridges highlight in Sigma.js, and comparing Bridge-Aware GraphRAG vs. Vector RAG side-by-side.

---

## Phase 7: Chaos Engineering, Load Testing & Cloud Deployment (AWS + Terraform)

**Objective:** Validate system resilience under concurrent load and adversarial failures, and deploy the hybrid CPU/GPU architecture to AWS via Infrastructure as Code.

**Deliverables:**
- **Chaos & Load Testing Suite (`Locust`, Pyramid Layer 5):**
  - Fault-injection middleware simulating HTTP 429 rate limits, worker crashes, and silent LLM failures (truncated JSON, invalid Cypher, hallucinated edges) under concurrent query and ingestion traffic.
  - Verification of circuit-breaker tripping, Unit of Work rollbacks, semantic cache fallback, and zero graph corruption under chaos.
- **Infrastructure as Code (`Terraform` on AWS):**
  - **Always-on CPU tier:** AWS ECS/EC2, ECR, S3 (artifacts/checkpoints), networking/IAM, hosting FastAPI Gateway, Next.js UI, LangGraph ingestion workers, Neo4j, Redis, PostgreSQL, and Observability/MLflow services.
  - **Elastic / Spot GPU tier:** On-demand or spot AWS `g5`/`g6` (or Modal) instances for **vLLM** serving and **Ray** distributed training jobs, with scale-to-zero / cost-optimization policies.
- **Production CI/CD (GitHub Actions):**
  - Automated multi-stage Docker builds pushed to AWS ECR.
  - Full automated test pyramid enforcement (Layers 1–4 gating PR merges, scheduled/manual Layer 5 chaos & distributed training pipelines).

**Exit Criteria:**
- Cloud-deployed EvoGraph platform passes all 5 layers of the testing pyramid, serves the 4-screen Next.js demo over HTTPS, and logs reproducible results for all 5 experimentation tracks in MLflow.
