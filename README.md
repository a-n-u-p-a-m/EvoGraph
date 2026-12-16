# EvoGraph

**A Dual-Level GraphRAG, Custom GPU Kernel, RLVR Alignment, & Continuous-Batching Serving Platform** for tracing interdisciplinary ML research lineages across **Mechanistic Interpretability**, **GraphML**, and **Causal AI**.

> **Technical Write-Up:** [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) (workshop-paper style: method, setup, ablations, error taxonomy, limitations) · **Full Experiment Tables:** [EXPERIMENTS_REPORT.md](EXPERIMENTS_REPORT.md) · **Build Log:** [EXPLANATION.md](EXPLANATION.md)

---

## Headline Empirical Results (Zero Simulations — Single RTX 4050 6 GB + Live Docker)

All retrieval comparisons enforce **strictly equal node/passage budgets**, report **5,000-resample paired bootstrap $\Delta$ CIs with Holm–Bonferroni correction (`p_holm`)**, and use pinned seeds (`make reproduce-fast` / `make reproduce-full`).

| Evaluation Axis | Headline Measurement | Strongest Baseline / Comparison | Statistical / Methodological Check |
|---|---|---|---|
| **Auto-Built 300-Paper OpenAlex Graph** (`445` nodes, `2,258` real citation/concept edges, $B=8$, `120` cross-domain Qs) | **Recall@8 `0.8187`**, **All-Path Hit `65.0%`** | vs. HippoRAG-PPR `0.6806` (`26.7%` hit), BM25+Dense `0.6208` (`3.3%`) | **`+13.82 pp [+10.4, +17.2]`**, `p_holm = 0.0006` |
| **Public Multi-Hop Benchmarks** (`HotpotQA`, `2WikiMultiHopQA`, `MuSiQue`, `n=200` each, `6,360` pooled Wiki articles) | **HotpotQA $B=5$:** `0.9225` SupRec (`0.850` AllHit); **2Wiki $B=5$:** `0.8712` SupRec (`0.428` QA F1) | Beats BM25+Dense (`0.865` / `0.700`, `p_holm ≤ 0.0098`); ties HippoRAG-PPR (`0.930` / `0.869`, `p_holm = 0.635`) | Isolates where uniform PPR suffices vs. where cross-domain bridge stitching wins |
| **Calibrated Abstention** (disjoint 50 cal / 50 test split incl. 25 near-domain ML traps, exact `service.py` scorer) | **Test AURC `0.1534`** (matches oracle `0.1534`); `100.0%` coverage / `88.0%` abstention at frozen $\tau^*=0.32$ | Calibrated strictly on disjoint `n=50` split | Zero threshold leakage; identical scorer in production |
| **ACL Local Push PPR & Incremental Tarjan** (`10k–100k` nodes) | **ACL Local PPR:** **`550.5×`** speedup on `100k` connected BA (`7.36 ms` vs. `4,051 ms`, `0.51%` graph touched); **Tarjan:** `1,040×` at $|V_{\text{comp}}|=50$ (`0.195 ms`) | Component-local Tarjan candidly saturates at `0.81×` on a single `100k` giant component | 40-example Hypothesis exact-parity verification |
| **Triton 3.3.1 GPU Kernels** (`do_bench`, 5 interleaved repeats, locked `2370 MHz`, RTX 4050 `192 GB/s` roofline) | **Fused RMSNorm+Residual:** **`5.10×`** fwd (`0.795 ms`, `87.9%` peak BW); **SwiGLU:** **`1.67×`** fwd (`0.598 ms`, `87.6%` peak BW) | Matches `torch.compile` Inductor (`0.799 ms` / `0.606 ms`) on fwd; Inductor leads RMSNorm bwd (`2.21` vs. `2.72 ms`) | `assert_close` parity + `TORCH_LOGS="output_code"` inspection |
| **RLVR Alignment on Paper-Disjoint Split** (`440` train / `48` test across 6 unseen papers, `Qwen2.5-0.5B-Instruct`) | **QLoRA + TRL GRPO:** Indep NLI **`0.8269`**, `100%` Clean EOS, `0.0053` 3-gram rep, `100%` `qwen2.5:7b` judge (`1.65 GB` VRAM) | Crushes offline TRL DPO (`0.2359` NLI, `29.2%` EOS, `p_holm = 0.0048`); modest trend over SFT (`0.7809` NLI, `p_raw = 0.088`) | Independent NLI + 7B judge; zero length clipping |
| **Serving Bottleneck Closure** (`15u × 60s` matched Locust, live Neo4j + Redis + Postgres) | **Decoupled CPU BGE + Docker vLLM:** **`15.09 req/s`** Cold (`0%` fail), **`1,100 ms` p95** (`cache_hit` `350/1,200 ms`, `cache_miss` `1,300/1,768 ms`) | vs. Serialized Ollama: `1.20–1.70 req/s`, **`38,000–46,000 ms` p95** (**`34–42×` p95 reduction**, **`8.4–12.6×` throughput**) | Split hit/miss Locust operating points; standalone Docker vLLM `3.49×` tok/s & `16.3×` lower TTFT vs. Ollama at $C=8$ |

---

## System Architecture

```mermaid
flowchart LR
    U["Researcher / Next.js + Sigma.js UI"] --> GW["FastAPI Gateway (:8000)<br/>Rate Limit + Input Guardrail (DeBERTa-v3)"]
    GW --> EMB["Dedicated CPU BGE Sidecar (:11435)<br/>LRU Cache + Keep-Alive Pool"]
    GW --> RC["Redis 7.4 Semantic Cache<br/>Filter-Scoped + Directional Guard"]
    GW --> RET["Dual-Level GraphRAG Retriever<br/>RRF + ACL Local PPR + Bridge Stitching"]
    RET --> N4J["Neo4j 5.24 (HNSW + Typed Lineages<br/>+ PDF Chunks + Quantitative Claims)"]
    GW --> VLLM["Docker vLLM (:8001)<br/>FP16 + CUDA Graphs + APC + PagedAttention"]
    VLLM --> GRD["Output Grounding Verifier<br/>DeBERTa-v3 NLI + Chunk Quarantine"]
    GW --> OBS["Prometheus + Grafana + OTel + Langfuse + MLflow"]
    PDF["arXiv PDF / OpenAlex"] --> ING["Redis Streams Cold Path<br/>PyMuPDF + PostgreSQL HITL + Incremental Tarjan"] --> N4J
```

---

## Negative Results & Falsified Hypotheses (Kept Candidly)

1. **Parameter-Matched MoLE Ablation (5 seeds, `N=113`):** Matching parameter count (`50,688` params) showed dense LoRA `r=66` (`val_Cos = 0.8872`) and frozen uniform averaging (`0.8867`) **outperform** learned Top-2 MoLE routing (`0.8635`, `12.6×` slower). Earlier gains over `r=16` were parameter capacity, not learned routing; further MoLE investment was halted.
2. **Zero-Shot / 3× Self-Consistent Small-LLM PDF Triple Extraction:** Raw `3B` extraction hit Entity F1 `0.267` / Typed Relation F1 `0.105` on 5 gold papers; upgrading to `qwen2.5:7b` + Method/Related-Work + 3× self-consistency raised Entity Precision (`0.300 → 0.385`) but lowered recall (`0.200`, `15`-paper gold Entity F1 `0.236`). Structured citation/concept linking (OpenAlex) proved far more reliable for large auto-built graphs.
3. **Tarjan Bridge Weighting on Encyclopedic Wikipedia Graphs:** On HotpotQA and MuSiQue, uniform HippoRAG-style PPR matched or slightly edged Tarjan bridge-weighted PPR (`+0.8–2.2 pp`, n.s.) because many structural bridges in encyclopedic mention graphs are degree-1 pendant stubs. Bridge weighting + shortest-path stitching excels specifically on **interdisciplinary citation/concept graphs** (`+13.8 pp` over HippoRAG-PPR on the 300-paper OpenAlex graph, `p_holm = 0.0006`).
4. **Offline DPO Likelihood Displacement:** Offline `TRL DPOTrainer` overfit synthetic negative pairs (`loss → 0.0116`), collapsing independent NLI from `0.781 → 0.236` and Clean EOS from `97.9% → 29.2%`, whereas on-policy KL-regularized GRPO remained stable and reduced repetition `-61%`.
5. **Component-Local Tarjan on Single Giant Components:** On a connected Barabási–Albert graph (`|V_comp| = N`), component-local Tarjan offers `0.76–0.81×` (overhead vs. full recompute); speedups scale inversely with $|V_{\text{comp}}| / |V|$ (`1,040×` at $|V_{\text{comp}}|=50$ → `3.7×` at $15\text{k}$).

---

## Limitations

- **Single-GPU Hardware Scope:** Multi-rank PyTorch FSDP2 (`fully_shard` `DTensor` `4×` sharding) and DCP `4 → 2` resharding (`7.45e-9` max weight diff) are verified over single-node multi-process `gloo` rather than multi-GPU `NCCL` bandwidth scaling (cloud GPU rental intentionally excluded).
- **Prompt-Injection Precision/Recall Tradeoff:** At the production low-FPR operating point on public `deepset/prompt-injections` (`n=662`), precision is `96.4%` (`1.0%` FPR), while recall is `40.7%` (F1 `0.572`) due to non-English/subtle roleplay payloads; indirect PDF-chunk defense achieves `100%` precision (`0/50` FP) at `22%` recall. Defense-in-depth relies on deterministic read-only `CypherASTValidator` + `OutputGroundingVerifier`.
- **Human Evaluation Agreement ($\kappa$):** `data/experiments/human_eval_labeling_sheet.csv` exports 100 `(question, reference, candidate, qwen2.5:7b judge)` rows and `scripts/compute_cohens_kappa.py` computes Cohen's $\kappa$ once human labels are entered; no human labels are simulated.

---

## Quick Start & One-Command Reproduction

```bash
# 1. Verify full test, lint, and typecheck gates (74 Python + 3 Vitest)
make lint
make typecheck
make test

# 2. Reproduce CPU-fast Tier 1 statistics, Tarjan, ACL PPR, and calibrated abstention
make reproduce-fast

# 3. Reproduce full GPU + public multi-hop + OpenAlex + RLVR suite (requires CUDA + Ollama)
make reproduce-full

# 4. Launch full 10-container Docker stack (Neo4j, Redis, Postgres, API, Web, MLflow, Langfuse, Grafana)
make up
```
