# EvoGraph — End-to-End Execution Pipeline Runbook

> **Scope:** Complete, step-by-step operational runbook from downloading scientific papers → local Docker infrastructure → Neo4j graph construction & Cold Path 1 agentic ingestion → Cold Path 2 distributed FSDP2/MoLE/Triton fine-tuning → vLLM Multi-LoRA & Cascade serving → 4-screen Next.js + Sigma.js application → 5-layer testing & Locust chaos verification → final AWS + Terraform cloud deployment.

---

## End-to-End Lifecycle Overview

```mermaid
flowchart TD
    S0["Stage 0: Toolchain & .env Setup"] --> S1["Stage 1: Download Research PDFs (arXiv)"]
    S1 --> S2["Stage 2: Boot Docker Stack (Neo4j, Redis, Postgres, MLflow, Langfuse, OTEL, Prom/Grafana)"]
    S2 --> S3["Stage 3: Neo4j Schema + Graph Construction (Seed + Cold Path 1 LangGraph + Tarjan)"]
    S3 --> S4["Stage 4: Baseline Ablations (Tracks 1 & 5 -> MLflow)"]
    S4 --> S5["Stage 5: Cold Path 2 (Ray Data -> Liger/Triton -> 4-Expert MoLE -> FSDP2 + DCP -> S3/MLflow)"]
    S5 --> S6["Stage 6: vLLM Cascade Serving (Qwen3-4B Multi-LoRA + Qwen3-30B-A3B MoE + Track 4)"]
    S6 --> S7["Stage 7: Run Full-Stack App (FastAPI Gateway + 4-Screen Next.js/Sigma.js UI)"]
    S7 --> S8["Stage 8: 5-Layer Testing Pyramid + Locust Chaos Stress Test"]
    S8 --> S9["Stage 9: Push to GitHub & Verify CI Gates"]
    S9 --> S10["Stage 10: Final Cloud Deployment (Docker ECR + Terraform AWS CPU Tier + Elastic GPU)"]
```

---

## Stage 0: Prerequisites & Workspace Setup

### Required Local Tools
- **Python 3.11 / 3.12** + **`uv`**
- **Docker Desktop** (Engine running with WSL 2 backend on Windows)
- **Node.js 20+** & **`npm`**
- *(Optional, for Stages 5 & 6)* **NVIDIA GPU + CUDA + NVIDIA Container Toolkit** (local workstation or cloud `g5`/`g6` / A100 / H100) + Hugging Face token (`HF_TOKEN`)
- *(Optional, for Stage 10)* **AWS CLI v2** + **Terraform >= 1.8**

### Initialize Local Environment
```powershell
cd C:\Users\Anupam\OneDrive\Desktop\LEARNING\PROJECTS\Project1\EvoGraph

# 1. Create local .env from template
Copy-Item .env.example .env

# 2. Verify Python virtual environment (already created in .venv; recreate if needed)
uv venv .venv --python 3.12
uv pip install --python .\.venv\Scripts\python.exe -e ".[dev]"

# 3. Verify frontend dependencies
cd web
npm install --no-audit --no-fund
cd ..
```

*(Optional extras depending on which stages you run locally:)*
```powershell
# For live PDF parsing (IBM Docling) & LangGraph compilation (Cold Path 1)
uv pip install --python .\.venv\Scripts\python.exe -e ".[ingestion]"

# For live Locust load tests, Ragas, & MLflow logging
uv pip install --python .\.venv\Scripts\python.exe -e ".[eval]"

# On a Linux/CUDA GPU host ONLY — for Triton, Liger Kernel, PyTorch FSDP2, Ray, & vLLM
pip install -e ".[train,serving]"
```

---

## Stage 1: Download Research Papers (Corpus Acquisition)

Downloaded PDFs are stored inside git-ignored `data/papers/<domain>/` alongside `data/papers/manifest.json`.

### 1A. Preview & Download the Golden 30-Paper Benchmark Corpus
Fetches all 25 arXiv-hosted landmark papers across **Mechanistic Interpretability**, **GraphML**, and **Causal AI** (logging the 5 web/book-only sources like Distill's *Zoom In* and Pearl's *Causality* in `manifest.json`):
```powershell
# Preview download plan without network calls
.\.venv\Scripts\python.exe scripts\download_papers.py --golden --dry-run

# Download PDFs with polite 3-second arXiv rate limiting
.\.venv\Scripts\python.exe scripts\download_papers.py --golden
```

### 1B. Expand the Corpus per Domain (Optional)
```powershell
.\.venv\Scripts\python.exe scripts\download_papers.py --domain mechanistic_interpretability --limit 15
.\.venv\Scripts\python.exe scripts\download_papers.py --domain graph_ml --limit 15
.\.venv\Scripts\python.exe scripts\download_papers.py --domain causal_ai --limit 15
```
You may also place any custom PDFs directly inside `data/papers/{mechanistic_interpretability,graph_ml,causal_ai}/`.

---

## Stage 2: Start Local Infrastructure & Observability (Docker Compose)

Starts all stateful backing stores and telemetry services defined in `docker-compose.yml`:
- **Neo4j 5.24 Community** (`:7474` HTTP, `:7687` Bolt, APOC enabled, native vector index ready)
- **Redis 7.4** (`:6379`, AOF persistence for Semantic Cache + Redis Streams)
- **PostgreSQL 16** (`:5432`, auto-bootstraps 3 isolated DBs via `infra/postgres/init-databases.sql`: `evograph_checkpoints`, `mlflow_db`, `langfuse_db`)
- **MLflow Tracking & Model Registry** (`:5000`)
- **Langfuse LLM Observability** (`:3001`)
- **OpenTelemetry Collector** (`:4317` gRPC, `:4318` HTTP, `:8889` Prom metrics)
- **Prometheus** (`:9090`) & **Grafana** (`:3002`, auto-provisioned Prometheus datasource)

```powershell
docker compose up -d
docker compose ps
```

Verify key infrastructure dashboards:
| Service | Local URL | Default Credentials |
|---|---|---|
| Neo4j Browser | http://localhost:7474 | `neo4j` / `evograph_dev_password` |
| MLflow UI | http://localhost:5000 | None (local) |
| Langfuse UI | http://localhost:3001 | Create local admin on first visit |
| Prometheus | http://localhost:9090 | None |
| Grafana | http://localhost:3002 | `admin` / `evograph_dev_password` |

---

## Stage 3: Neo4j Schema Provisioning & Multi-Domain Graph Construction

### 3A. Apply Idempotent Neo4j Constraints, Indexes & Native Vector Index + Seed Golden 30 Graph
Run this one-liner once Neo4j is healthy (`docker compose ps`) to create the `Entity.id` uniqueness constraint, domain/type/articulation indexes, cosine native vector index, seed the Golden 30-paper multi-domain graph, and run **Tarjan's algorithm** to tag articulation nodes (`causal_abstraction`, etc.) and cross-domain bridge edges:

```powershell
.\.venv\Scripts\python.exe -c "
from neo4j import GraphDatabase
from evograph.config import load_config
from evograph.graph import CommandManager, Neo4jSchemaManager, Neo4jUnitOfWork
from evograph.ingestion import seed_golden_corpus

cfg = load_config()
driver = GraphDatabase.driver(cfg.neo4j.uri, auth=(cfg.neo4j.user, cfg.neo4j.password))
with driver.session(database=cfg.neo4j.database) as session:
    applied = Neo4jSchemaManager(cfg.neo4j).apply(session)
    print(f'Applied {applied} Neo4j DDL statements.')

uow_factory = lambda: Neo4jUnitOfWork(driver, database=cfg.neo4j.database)
analysis = seed_golden_corpus(uow_factory=uow_factory, command_manager=CommandManager(uow_factory))
print(f'Seeded graph: components={analysis.component_count}, articulations={len(analysis.articulation_node_ids)}, bridges={len(analysis.bridge_edge_ids)}, cross_domain={len(analysis.cross_domain_edge_ids)}')
driver.close()
"
```

### 3B. Initialize PostgreSQL Checkpoints Table (for Cold Path 1 LangGraph HITL)
```powershell
.\.venv\Scripts\python.exe -c "
from evograph.config import load_config
from evograph.ingestion import PostgresCheckpointStore

cfg = load_config()
store = PostgresCheckpointStore(cfg.postgres.dsn)
store.ensure_schema()
print('PostgreSQL ingestion_checkpoints schema ready.')
"
```

### 3C. Run Cold Path 1 Autonomous Ingestion on New Papers
With vLLM running (Stage 6) and `[ingestion]` extras installed:
1. Enqueue papers via `POST /api/v1/ingest` (or Screen 3 of the Next.js UI at `http://localhost:3000`) onto Redis Streams (`evograph:ingestion:jobs`).
2. `IngestionStreamWorker` consumes batches through the 6-stage Chain of Responsibility (`ParseStage` [Docling/MinerU] → `TripletExtractionStage` [`Qwen3-4B` + `xgrammar` + cyclic self-retry] → `EntityResolutionStage` [cosine $\tau$] → `ConflictCheckStage` [`Qwen3-30B-A3B` arbitration] → `HITLGateStage` [pauses to Postgres if flagged] → `AtomicCommitAndTarjanStage` [Neo4j UoW commit + incremental Tarjan recomputation]).
3. Any paused threads appear in `GET /api/v1/hitl/pending` and Screen 3 of the UI for Approve/Reject or 1-click `CommandManager` rollback.

---

## Stage 4: Run Baseline Experimentation Sweeps (Tracks 1 & 5 → MLflow)

Run **Track 1** (Vector-Only vs. Hybrid vs. $k$-Hop $k \in \{1,2,3\}$ vs. Bridge-Aware GraphRAG) and **Track 5** (Entity-Resolution $\tau \in \{0.78, 0.85, 0.92\}$ + `xgrammar` vs. raw prompting) and log all metrics into MLflow (`http://localhost:5000`):

```powershell
.\.venv\Scripts\python.exe -c "
from evograph.graph import CommandManager, InMemoryGraphStore, InMemoryUnitOfWork
from evograph.ingestion import seed_golden_corpus, run_track5_entity_resolution_sweep
from evograph.retrieval import run_track1_retrieval_sweep

store = InMemoryGraphStore()
uow_f = lambda: InMemoryUnitOfWork(store)
seed_golden_corpus(uow_factory=uow_f, command_manager=CommandManager(uow_f))

with uow_f() as uow:
    t1 = run_track1_retrieval_sweep(uow.repo)
for row in t1:
    print('Track 1:', row.model_dump())

for row in run_track5_entity_resolution_sweep():
    print('Track 5:', row.model_dump())
"
```
*(When `mlflow` is installed via `pip install -e ".[eval]"`, call `log_track1_to_mlflow(t1, tracking_uri="http://localhost:5000")` and `log_track5_to_mlflow(t5, tracking_uri="http://localhost:5000")` to persist runs to MLflow.)*

---

## Stage 5: Cold Path 2 — Synthetic Data, Kernels, MoLE & Distributed FSDP2 Fine-Tuning

> **Hardware Requirement:** Stages 5B–5D require a Linux/CUDA NVIDIA GPU machine (e.g. local RTX/A100 or AWS `g5`/`g6`) with `pip install -e ".[train]"`. Stage 5A (synthetic trajectory generation) also works locally on CPU.

### 5A. Generate Multi-Hop Synthetic Reasoning Trajectories (Ray Data)
Mines 1–3 hop within-domain, cross-domain bridge, and read-only NL2Cypher trajectories directly from the graph and exports SFT JSONL:
```powershell
.\.venv\Scripts\python.exe -c "
from evograph.graph import CommandManager, InMemoryGraphStore, InMemoryUnitOfWork
from evograph.ingestion import seed_golden_corpus
from evograph.training import generate_synthetic_trajectories, export_trajectories_jsonl

store = InMemoryGraphStore()
uow_f = lambda: InMemoryUnitOfWork(store)
seed_golden_corpus(uow_factory=uow_f, command_manager=CommandManager(uow_f))

with uow_f() as uow:
    trajs = generate_synthetic_trajectories(uow.repo, max_hops=3, max_trajectories=100, use_ray_data=True)
count = export_trajectories_jsonl(trajs, 'data/training/synthetic_trajectories.jsonl')
print(f'Exported {count} synthetic multi-hop trajectories to data/training/synthetic_trajectories.jsonl')
"
```

### 5B. Benchmark Custom Triton Kernel & Liger Kernel (Track 2 — GPU Host)
Validates numerical parity (`torch.testing.assert_close`) and profiles tokens/sec + peak HBM VRAM across PyTorch Eager, `torch.compile`, Liger Kernel, and our custom tiled `@triton.jit` fused SwiGLU kernel:
```bash
python -c "
from evograph.kernels import apply_liger_optimizations, benchmark_swiglu_backends_torch
print('Liger patch:', apply_liger_optimizations('qwen3'))
for r in benchmark_swiglu_backends_torch():
    print(r.model_dump())
"
```

### 5C. Distributed Fine-Tuning: 4-Expert MoLE + PyTorch FSDP2 + Ray Train + DCP (GPU Host)
1. Patch the base model (`Qwen/Qwen3-4B` or `Qwen3-8B`) with **Liger Kernel** (`apply_liger_optimizations`) and replace target linear projections with **4-expert `MoLELinear`** (`build_torch_mole_linear`, experts: `mech_interp`, `graph_ml`, `causal_ai`, `bridge_cypher`, top-$k=2$ router + Switch load-balancing loss $\mathcal{L}_{\text{aux}}$).
2. Wrap transformer layers using a **Strategy** sharding config from `src/evograph/training/fsdp2_trainer.py`:
   - `FullShardBF16Strategy()` (`reshard_after_forward=True`, `bf16` params + `fp32` reduce-scatter)
   - `HybridZero2BF16Strategy()` (`reshard_after_forward=False`)
   - `QLoRAFSDP2Strategy()` (`nf4_qlora`)
3. Save fault-tolerant sharded checkpoints periodically via `DCPCheckpointManager.save_torch_dcp(...)` synced to AWS S3 (`s3://evograph-artifacts-dev/dcp/`).
4. Export the 4 trained LoRA adapters into `./data/adapters/{mech_interp,graph_ml,causal_ai,bridge_cypher}` and register the model version in **MLflow Model Registry** (`http://localhost:5000`).

---

## Stage 6: Serving Open-Weight Models with vLLM (Small/Large Cascade)

### Option A: Docker Compose GPU Overlay (Recommended on GPU Host)
Starts `vllm-small` (`Qwen/Qwen3-4B`, port `8001`, Non-Thinking, Automatic Prefix Caching, `xgrammar`, Multi-LoRA mounted from `./data/adapters`) and `vllm-large` (`Qwen/Qwen3-30B-A3B` MoE, port `8002`, Thinking mode, `fp8` KV cache, `xgrammar`):
```bash
export HF_TOKEN=hf_your_token_here
docker compose -f docker-compose.yml -f infra/serving/vllm-compose.gpu.yml up -d
```

### Option B: Generate Exact `vllm serve` CLI Flags (Including Track 4 Sweep Matrix)
Inspect or execute the exact vLLM commands built by `src/evograph/serving/vllm_launch.py`:
```powershell
.\.venv\Scripts\python.exe -c "
from evograph.serving import build_vllm_serve_args, default_small_server_spec, default_large_server_spec, build_track4_sweep_configs

print('SMALL:', ' '.join(build_vllm_serve_args(default_small_server_spec())))
print('LARGE:', ' '.join(build_vllm_serve_args(default_large_server_spec())))
print('Track 4 sweep count:', len(build_track4_sweep_configs()))
"
```

### Verify vLLM Endpoints & Prometheus Scraping
```bash
curl http://localhost:8001/v1/models
curl http://localhost:8002/v1/models
```
Prometheus (`infra/observability/prometheus.yml`) automatically scrapes `vllm-small` (`:8001/metrics`) and `vllm-large` (`:8002/metrics`) for TTFT, TPOT/ITL, throughput, and Prefix Cache Hit Rate!

*(Note: If you do not have a local GPU, EvoGraph's FastAPI Gateway runs seamlessly in offline grounded-synthesis mode for local development and demo walkthroughs.)*

---

## Stage 7: Run the Full-Stack Application (FastAPI + 4-Screen Next.js/Sigma.js UI)

### Option A: Local Development Mode (Fastest Iteration)
**Terminal 1 — FastAPI Hot Path Gateway (`http://localhost:8000`):**
```powershell
cd C:\Users\Anupam\OneDrive\Desktop\LEARNING\PROJECTS\Project1\EvoGraph
.\.venv\Scripts\uvicorn.exe evograph.api.main:create_app --factory --host 0.0.0.0 --port 8000 --reload
```
*(Set `$env:EVOGRAPH_OTEL_ENABLED="true"` before starting `uvicorn` if you want live OTLP trace export into the Docker OpenTelemetry Collector on `:4317`.)*

**Terminal 2 — Next.js + Sigma.js WebGL UI (`http://localhost:3000`):**
```powershell
cd C:\Users\Anupam\OneDrive\Desktop\LEARNING\PROJECTS\Project1\EvoGraph\web
npm run dev
```

### Option B: Containerized Docker Mode (Multi-Stage Production Images)
Builds and runs `docker/api.Dockerfile` alongside all backing stores using Compose profiles:
```powershell
docker compose --profile app up -d --build
```
And to build/run the multi-stage Next.js container (`docker/web.Dockerfile`):
```powershell
docker build -f docker/web.Dockerfile -t evograph-web:local .
docker run -p 3000:3000 -e NEXT_PUBLIC_EVOGRAPH_API_URL=http://localhost:8000 evograph-web:local
```

### Explore the 4-Screen Workspace (`http://localhost:3000`)
1. **Graph Explorer:** Interactive Sigma.js WebGL canvas of all 3 domains, `★` Tarjan articulation nodes, rose cross-domain bridges, search, and Node & Lineage Inspector.
2. **Split-Pane Q&A:** WebSocket streaming + **"Compare vs. Vector RAG"** toggle + Cypher AST read-only badge + grounding score + prompt-injection test button.
3. **Ingestion & HITL:** Enqueue papers onto Redis Streams, review paused Postgres HITL checkpoints, or click **Undo Last Commit** to trigger `CommandManager` rollback.
4. **Telemetry & Ablations:** Live Hot Path stats + all 5 Experimentation Tracks (Tracks 1–5).

---

## Stage 8: Run the Complete 5-Layer Automated Testing Pyramid & Chaos Stress Test

```powershell
cd C:\Users\Anupam\OneDrive\Desktop\LEARNING\PROJECTS\Project1\EvoGraph

# Static Quality & Typing
.\.venv\Scripts\ruff.exe check src tests scripts
.\.venv\Scripts\mypy.exe src

# Layer 1 (Unit & Hypothesis: Tarjan invariants, Cypher AST rules, UoW rollback, FastAPI contracts)
.\.venv\Scripts\pytest.exe tests/unit -v

# Layer 2 (Kernel & Distributed Correctness: tiled SwiGLU, MoLE aux loss, 1-vs-N parity, DCP recovery)
.\.venv\Scripts\pytest.exe tests/kernels -v

# Layer 3 (Integration & Contract: ephemeral Neo4j, Redis, & PostgreSQL via Testcontainers + Docker)
.\.venv\Scripts\pytest.exe tests/integration -v

# Layer 4 (CI Regression Gates: Golden 30-paper multi-hop benchmark + adversarial injection suite)
.\.venv\Scripts\pytest.exe tests/eval -v

# Layer 5A (Automated Chaos Resilience: HTTP 429s, truncated JSON, mutating Cypher, hallucinated edges)
.\.venv\Scripts\pytest.exe tests/chaos -v

# Frontend Typecheck & Production Build Verification
cd web
npm run typecheck
npm run build
cd ..
```

### Layer 5B: Live Concurrent Locust Load Test
With FastAPI running on `http://localhost:8000`:
```powershell
.\.venv\Scripts\locust.exe -f tests/chaos/locustfile.py --host http://localhost:8000 --users 25 --spawn-rate 5
```
Open **http://localhost:8089**, launch the swarm, and watch live request rates, p95 latency, cache hit rate, and adversarial block metrics in Grafana (`http://localhost:3002`) and Prometheus (`http://localhost:9090`).

---

## Stage 9: Git Workflow & GitHub Actions CI/CD

When ready to publish your local commits to GitHub:
```powershell
cd C:\Users\Anupam\OneDrive\Desktop\LEARNING\PROJECTS\Project1\EvoGraph
git status
git log --oneline -n 10
git push origin main
```
Pushing or opening a PR triggers `.github/workflows/ci.yml`, which automatically runs:
1. `ruff check src tests`
2. `mypy src`
3. Pyramid Layer 1 (`tests/unit`)
4. Pyramid Layer 2 (`tests/kernels`)
5. Pyramid Layer 4 blocking RAG & adversarial guardrail gates (`tests/eval`)
6. Pyramid Layer 5 automated chaos resilience (`tests/chaos`)

---

## Stage 10: Final Cloud Deployment Blueprint (AWS + Terraform)

> **Status:** Documented runbook only — **not yet provisioned or executed**. All IaC modules live under `infra/terraform/`.

### Target Hybrid CPU + Elastic GPU Cloud Topology
1. **Always-On CPU Tier (Low Fixed Cost — AWS VPC):**
   - **Amazon ECR:** Private container registries for `evograph-api`, `evograph-worker`, and `evograph-web`.
   - **Amazon ECS (Fargate) or EC2:** Runs the stateless FastAPI Gateway behind an HTTPS Application Load Balancer (ACM TLS), the Next.js frontend, Cold Path 1 `IngestionStreamWorker` containers, and the observability stack (OTEL Collector, Prometheus, Grafana, MLflow, Langfuse).
   - **Stateful Data Layer:**
     - **Neo4j** (Neo4j AuraDB or dedicated EBS-backed EC2 node with Bolt TLS)
     - **Amazon ElastiCache for Redis** (Semantic Cache + Redis Streams)
     - **Amazon RDS for PostgreSQL** (isolated schemas/DBs for LangGraph checkpoints, MLflow backend, Langfuse)
     - **Amazon S3 (`evograph-artifacts-prod`):** Stores uploaded PDFs, PyTorch DCP checkpoints, MLflow artifacts, and promoted LoRA/MoLE adapters.
2. **Elastic / Spot GPU Tier (Scale-to-Zero Cost Optimization):**
   - **vLLM Inference:** AWS EC2 Spot/On-Demand `g5.xlarge` / `g6.xlarge` (for `Qwen3-4B` Multi-LoRA) and `g5.12xlarge` / `g6.12xlarge` (or **Modal** serverless GPU endpoints) for `Qwen3-30B-A3B` MoE—auto-scaling down to zero during idle periods.
   - **Cold Path 2 Distributed Training:** Ephemeral Ray Cluster on spot GPU nodes pulling synthetic trajectories from S3, checkpointing via PyTorch DCP to S3 (surviving spot preemptions cleanly), and promoting validated LoRA adapters via MLflow Registry.

### Deployment Command Sequence (When Ready to Deploy)
```bash
# 1. Authenticate AWS CLI & build/push multi-stage Docker images to ECR
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com
docker build -f docker/api.Dockerfile -t <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/evograph-api:latest .
docker build -f docker/worker.Dockerfile -t <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/evograph-worker:latest .
docker build -f docker/web.Dockerfile -t <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/evograph-web:latest .
docker push <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/evograph-api:latest
docker push <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/evograph-worker:latest
docker push <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/evograph-web:latest

# 2. Provision AWS infrastructure with Terraform (after authoring .tf modules in infra/terraform/)
cd infra/terraform
terraform init
terraform plan -out=tfplan
terraform apply tfplan

# 3. Run post-deploy smoke checks against ALB HTTPS endpoint
curl https://<ALB_DOMAIN>/health
curl https://<ALB_DOMAIN>/api/v1/graph
```

---

## Quick Troubleshooting Reference

| Symptom | Fix |
|---|---|
| `docker` not recognized in terminal | Ensure Docker Desktop is installed & running, `C:\Program Files\Docker\Docker\resources\bin` is in Windows `Path`, and restart the terminal/IDE. |
| Layer 3 `tests/integration` skipped | Docker daemon is not running or unreachable; launch Docker Desktop and re-run `pytest tests/integration -v`. |
| UI shows API connection error | Start FastAPI (`uvicorn evograph.api.main:create_app --factory --port 8000`) and verify `http://localhost:8000/health` returns `{"status":"ok",...}`. |
| `docker compose down` cleanup | Use `docker compose down` (preserves DB volumes) or `docker compose down -v` (wipes Neo4j/Redis/Postgres volumes for a clean slate). |
