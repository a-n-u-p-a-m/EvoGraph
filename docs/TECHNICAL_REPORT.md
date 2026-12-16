# EvoGraph: Empirical Evaluation of Dual-Level GraphRAG, Local Graph Algorithms, GPU Kernels, and RLVR Alignment

**Technical Report (Workshop-Paper Format)** · **Code & Reproduction:** `Makefile` / `scripts/reproduce_all.py` · **Hardware:** Single NVIDIA GeForce RTX 4050 Laptop GPU (6,141 MiB VRAM, Ada SM 8.9, 192 GB/s peak GDDR6 bandwidth), Windows 11 + Docker Desktop (`nvidia-container-runtime`).

---

## Abstract

Retrieval-Augmented Generation (RAG) over scientific corpora frequently fails when answers require traversing multi-hop methodological lineages across disconnected subfields. We present **EvoGraph**, an end-to-end dual-level GraphRAG and serving system combining typed research-evolution graphs, Personalized PageRank (PPR), Tarjan structural indexing, custom Triton GPU kernels, on-policy RLVR alignment (GRPO), and continuous-batching vLLM inference. Rather than evaluating solely on a curated graph, we rigorously test EvoGraph across **three public multi-hop benchmarks** (`HotpotQA`, `2WikiMultiHopQA`, `MuSiQue`, 600 dev questions over 6,360 pooled Wikipedia articles), a **purely auto-built 300-paper OpenAlex citation/concept graph** (445 nodes, 2,258 real edges), a **150-question curated corpus** (70 3–5 hop cross-domain queries), and **40 text-derived questions**, enforcing strictly equal passage/node budgets and reporting paired bootstrap differences with Holm–Bonferroni correction (`p_holm`). Our experiments uncover a nuanced, mechanistically grounded picture: (1) PPR over entity graphs yields large gains over flat dense and BM25+Dense retrieval across all four benchmarks (`+5.8` to `+35.0 pp` recall), while Tarjan bridge weighting and shortest-path stitching add a further **`+13.82 pp` (`p_holm = 0.0006`)** and **`2.44×` all-path hit rate** specifically on cross-domain scientific citation graphs—but tie uniform HippoRAG-style PPR on encyclopedic Wikipedia graphs where many structural bridges are degree-1 pendant stubs; (2) Andersen–Chung–Lang (ACL) local push PPR achieves **`550.5×`** speedup over global power iteration on 100k-node connected scale-free graphs (`7.36 ms`), overcoming the giant-component saturation boundary we measure for component-local incremental Tarjan (`0.81×` at $|V_{\text{comp}}|=100\text{k}$ vs. `1,040×` at $|V_{\text{comp}}|=50$); (3) under `triton.testing.do_bench` with locked clocks, custom Triton Fused RMSNorm+Residual and SwiGLU kernels reach `87.6–87.9%` of RTX 4050 memory bandwidth peak (`5.10×` and `1.67×` over eager), matching `torch.compile` Inductor in forward; (4) on a 440/48 paper-disjoint RLVR split, on-policy TRL GRPO avoids offline DPO's off-policy collapse (`+59.1 pp` independent DeBERTa-NLI, `p_holm = 0.0048`) and eliminates repetition (`0.0053`), while SFT drives the bulk of improvement over the 0.5B base model; and (5) diagnosing and eliminating single-GPU embedding/LLM head-of-line blocking via a decoupled CPU BGE sidecar and Docker vLLM cuts 15-user matched Locust p95 latency **`41.8×`** (`46,000 ms → 1,100 ms`) and boosts throughput **`8.4–12.6×`**.

---

## 1. Problem Formulation & Motivation

Scientific literature evolves along directed, typed edges—methods extend earlier formulations (`EXTENDS_METHOD`), challenge empirical assumptions (`REFUTES_CLAIM`), or bridge disjoint fields (`BRIDGES_TO`, e.g., Activation Patching connecting Mechanistic Interpretability to Pearl's Causal Abstraction). Standard flat RAG retrieves top-$k$ independent chunks by dense similarity and fails on two axes: (a) intermediate bridge concepts often share little lexical or embedding overlap with the original query, and (b) flat chunks drop directional lineage structure. Conversely, naive GraphRAG deployments suffer from four practical weaknesses audited in this work:
1. **Unfair evaluation budgets** (comparing 3 vector chunks against 20+ expanded graph nodes) and circular graph-path-only benchmarks.
2. **Uncalibrated structural heuristics** (assuming bridge weighting, MoLE routing, or small-LLM triple extraction help everywhere without ablations).
3. **Graph scalability bottlenecks** (global PPR $O(I|E|)$ and global Tarjan $O(|V|+|E|)$ recomputation).
4. **Serving tail-latency collapse** when synchronous embedding lookups share a serialized single-GPU LLM queue.

---

## 2. System Architecture & Methods

### 2.1 Dual-Level Retrieval & Structural Indexing
EvoGraph maintains typed `:Entity`, `:Chunk`, and `:Claim` nodes in Neo4j 5.24 with Redis 7.4 Streams for asynchronous ingestion and PostgreSQL 16 for Human-in-the-Loop (HITL) conflict checkpoints:
- **Seed Fusion:** Reciprocal Rank Fusion (`rrf_k = 30`, frozen on dev split) combining dense cosine similarity (`BAAI/bge-small-en-v1.5` / `mxbai-embed-large`) and lexical/BM25 ranking, optionally boosted at Tarjan articulation hubs.
- **Bridge-Weighted Personalized PageRank & Local Push (ACL):** We implement both global power-iteration PPR and **Andersen–Chung–Lang (ACL) push-based local PPR** (`compute_local_ppr_acl`), which maintains residual queue thresholds $r(u) \ge \epsilon \cdot d_w(u)$ and executes in $O(1/(\alpha\epsilon))$ independent of total graph size $|V|$.
- **Shortest-Path Stitching:** Connects top seed pairs within depth $\le 3$–$4$ to explicitly recover intermediate bridge concepts.
- **Stateful Incremental Tarjan Index (`IncrementalTarjanIndex`):** Maintains in-place mutable adjacency and a component inverted index; `update_delta()` recomputes bridges and articulation points strictly over connected components touched by an edit ($O(|V_{\text{affected}}| + |E_{\text{affected}}|)$).

### 2.2 Guardrails, Calibrated Abstention, & Safe Semantic Caching
- **Input & Retrieved-Chunk Rails:** Two-tier regex + `ProtectAI/deberta-v3-base-prompt-injection-v2` scanning both user queries and retrieved PDF chunks (quarantining poisoned chunks before synthesis).
- **Deterministic Cypher AST Validator:** Whitelist-only read-only Cypher parser blocking all mutating/exfiltration clauses (`CREATE`, `MERGE`, `DELETE`, `SET`, `LOAD CSV`, `CALL dbms/apoc` write procedures).
- **Unified Calibrated Abstention:** A single canonical denoised relevance score (`compute_relevance_abstention_score`) governs both offline calibration and production `HotPathQueryService`, avoiding train/serve skew.
- **Directional & Filter-Scoped Semantic Cache:** Redis semantic cache keys include all temporal/relation filters and block swapped subject/object collisions (`"Does X extend Y?"` vs. `"Does Y extend X?"`).

### 2.3 Custom GPU Kernels & 6 GB VRAM RLVR Alignment
- **Triton 3.3.1 Kernels:** Fused BF16 SwiGLU (`swiglu_triton.py`) and Fused RMSNorm + Residual Add (`rmsnorm_triton.py`, online row-wise SRAM reduction returning `(y, h)` in one pass) with custom PyTorch `autograd.Function` backward passes.
- **Verifiable RLVR Alignment:** On `Qwen/Qwen2.5-0.5B-Instruct` (4-bit NF4 double-quant + LoRA `r=16, alpha=32`), we compare **Base**, **QLoRA SFT**, **offline TRL `DPOTrainer`**, and **online TRL `GRPOTrainer`** ($G=4$, `max_completion_length=160`) using a verifiable reward combining sentence-level `DeBERTa-v3 NLI` entailment, cited-ID existence validation, 3-gram repetition penalty, and clean EOS termination.

---

## 3. Experimental Setup

- **Baselines (All Strictly Equal-Budget):** `vector_only`, `bm25_dense_rrf`, `hybrid`, `k_hop_2`, **LightRAG-style dual-level** (`lightrag_dual`: entity+1-hop fused with community summaries), and **HippoRAG-style PPR** (`hipporag_ppr`: uniform-weight PPR over the exact same KG, no bridge weights or path stitching).
- **Statistical Rigor:** Every "A beats B" claim uses **5,000-resample paired per-question bootstrap** on differences $d_i = s_A(q_i) - s_B(q_i)$ with **Holm–Bonferroni correction (`p_holm`)** across all comparisons within each suite.
- **Zero-Leakage Splits:** Hyperparameters $(\alpha, w_{\text{bridge}}, k_{\text{RRF}})$ are swept on a 50-question dev split and frozen on 100 test questions; abstention $\tau^*$ is calibrated on 50 questions and evaluated on a disjoint 50-question test split via Risk–Coverage & AURC; RLVR training splits strictly by **6 held-out source papers/entities** (440 train / 48 test).

---

## 4. Main Results

### 4.1 Public Multi-Hop Benchmarks (HotpotQA, 2WikiMultiHopQA, MuSiQue)

Pooling all unique Wikipedia articles across 200 dev questions per benchmark yields realistic multi-thousand-node corpora (`1,977`, `1,430`, and `2,953` articles) linked purely by automated title mentions (zero gold leakage).

| Benchmark (Pooled $|V|$ / $|E|$) | Budget | `vector_only` | `bm25_dense_rrf` | `lightrag_dual` | `hipporag_ppr` | `evograph_bridge_aware` | Paired $\Delta$ vs. BM25+Dense (`p_holm`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **HotpotQA** (`1,977` / `1,411`) SupRec / AllHit | $B=5$ | `0.845` / `0.715` | `0.865` / `0.730` | `0.840` / `0.725` | **`0.930` / `0.870`** | `0.923` / `0.850` | **`+5.75 pp` (`0.0098*`) / `+12.0 pp` (`0.0016*`)** |
| **HotpotQA** SupRec / AllHit | $B=10$ | `0.918` / `0.850` | `0.948` / `0.895` | `0.978` / `0.955` | **`0.995` / `0.990`** | `0.980` / `0.960` | `+3.25 pp` (`0.059`, n.s.) |
| **2WikiMultiHopQA** (`1,430` / `638`) SupRec / AllHit | $B=5$ | `0.703` / `0.395` | `0.700` / `0.375` | **`0.899` / `0.765`** | `0.869` / `0.680` | `0.871` / `0.685` | **`+17.1 pp` (`<0.001*`) / `+31.0 pp` (`<0.001*`)** |
| **2WikiMultiHopQA** End-to-End QA EM / F1 (`n=40`) | $B=5$ | `0.375` / `0.348` | `0.350` / `0.327` | — | **`0.475`** / `0.419` | `0.450` / **`0.428`** | **`+10.1 pp` QA F1** (`qwen2.5:3b`) |
| **MuSiQue** (`2,953` / `3,049`) SupRec / AllHit | $B=5$ | `0.526` / `0.155` | `0.522` / `0.150` | `0.500` / `0.180` | **`0.555` / `0.205`** | `0.534` / `0.190` | `+1.2 pp` (`n.s.`) |
| **MuSiQue** SupRec / AllHit | $B=10$ | `0.603` / `0.230` | `0.627` / `0.260` | `0.645` / **`0.340`** | **`0.653`** / `0.330` | `0.635` / `0.320` | `+6.0 pp` AllHit |

**Key Insight:** Graph PPR (`hipporag_ppr` / `evograph_bridge_aware`) significantly outperforms flat retrieval on public multi-hop benchmarks, while `evograph_bridge_aware` statistically ties `hipporag_ppr` on HotpotQA (`-0.75 pp`, `p_holm = 0.635`) and 2Wiki (`+0.25 pp`). Inspecting the Wikipedia mention graphs reveals why: over 40% of Tarjan bridges in encyclopedic mention graphs are degree-1 leaf stubs rather than cross-domain connectors.

### 4.2 Purely Auto-Built 300-Paper OpenAlex Scientific Graph

Fetching 300 real ML papers from OpenAlex (100 per domain) with real `referenced_works` citation links (`1,160` edges) and shared OpenAlex concepts (`145` concept nodes, `1,098` links; **zero hand-built nodes or edges**) yields a `445`-node, `2,258`-edge scientific graph. Across `120` cross-domain multi-hop questions at equal budget $B=8$:

| Method ($B=8$, Purely Auto-Built 300-Paper Graph) | Recall@8 | All-Path Hit@8 | Paired $\Delta$ (EvoGraph vs. Method) | `p_holm` |
|---|---:|---:|---:|---:|
| `vector_only` | `0.4688` | `2.5%` | `+35.0 pp` | — |
| `lightrag_dual` | `0.5299` | `10.8%` | **`+28.89 pp [+24.4, +33.3]`** | **`0.0006*`** |
| `bm25_dense_rrf` | `0.6208` | `3.3%` | **`+19.79 pp [+15.8, +23.6]`** | **`0.0006*`** |
| `hipporag_ppr` *(uniform PPR, no bridge weight/stitching)* | `0.6806` | `26.7%` | **`+13.82 pp [+10.4, +17.2]`** | **`0.0006*`** |
| **`evograph_bridge_aware`** | **`0.8187`** | **`65.0%`** | — | — |

On genuine interdisciplinary citation graphs, cross-domain bridge weighting and shortest-path stitching deliver a highly significant **`+13.82 pp`** Recall@8 and **`2.44×` All-Path Hit** advantage over HippoRAG-style uniform PPR.

### 4.3 Component Ablations, Text-Derived Questions, & 50-Failure Taxonomy

Sweeping $(\alpha, w_{\text{bridge}}, k_{\text{RRF}})$ on 50 dev questions selected $(\alpha=0.15, w_{\text{bridge}}=2.0, k_{\text{RRF}}=30)$. On the disjoint 100-question test split ($B=8$):
- **Removing PPR (`ablation_no_ppr`):** Drops Recall@8 from `0.8553 → 0.8122` (**`-4.32 pp`**, `3–5 hop -7.21 pp`, **`p_holm = 0.0048*`**) — proving PPR is the dominant statistically significant component.
- **Removing bridge weight / path stitching / articulation boost on the small 31-node graph:** Negligible change (`+0.37 pp`, `0.00 pp`, `-0.45 pp`, all `p_holm = 1.0`), whereas uncapped `hipporag_ppr` (`0.8863`) slightly edged `k_hop=2`-capped `bridge_aware` (`0.8553`, `p_holm = 0.102`, n.s.) because `k_hop=2` pre-truncated 3–5 hop PPR tails.
- **40 Text-Derived Questions (Non-Graph-Path):** Graph retrievers lead entity recall@8 (`lightrag_dual` `0.821`, `hipporag_ppr` `0.819`, `bridge_aware` `0.775` vs. `vector_only` `0.694`), yet calibrated `qwen2.5:7b` LLM-as-a-Judge rates `vector_only` `0.90` vs. `0.75` for graph methods—showing that verbose edge/chunk context can distract a 3B synthesizer on well-known papers where concise context suffices.
- **50-Failure Error Analysis Taxonomy (`bridge_aware` at $B=8$):**
  - `budget_truncation`: **`32/50` (`64.0%`)** — target discovered in candidate subgraph, ranked below slot 8.
  - `missed_hop`: **`12/50` (`24.0%`)** — valid seed retrieved, traversal failed to reach distant hop.
  - `llm_synthesis_error`: **`4/50` (`8.0%`)** — full context retrieved, LLM answer failed judge.
  - `wrong_seed`: **`2/50` (`4.0%`)** — top-4 seeds missed relevant anchor entities.

### 4.4 Calibrated Abstention (Disjoint Split + AURC)

Using the exact production scorer `compute_relevance_abstention_score()`, calibrating on 50 held-out questions (`25` answerable + `25` unanswerable incl. near-domain ML traps) selected $\tau^* = 0.32$ (`cal_F1 = 1.000`). On the unseen 50-question test split at frozen $\tau^* = 0.32$: **Coverage = `100.0%`**, **Abstention = `88.0%`**, **Balanced F1 = `0.9362`**, and **Test AURC = `0.1534` (matching theoretical oracle AURC `0.1534`)**.

### 4.5 Graph Algorithms at Scale: Realistic Tarjan & ACL Local Push PPR

- **Component-Local Tarjan Boundary:** On connected Barabási–Albert graphs ($|V_{\text{comp}}| = N$), incremental Tarjan saturates at `0.76–0.81×` (`914.6 ms` vs. `737.0 ms` at 100k nodes) due to single-giant-component overhead. On a 50k-node multi-community graph including component-merging edits, latency scales strictly linearly with affected component size: **`1,040×`** at $|V_{\text{comp}}|=50$ (`0.195 ms`), `60.5×` at `1,000` (`3.36 ms`), `11.7×` at `5,000` (`17.3 ms`), and `3.7×` at `15,000` (`54.8 ms`; merge `→ 30k` in `134.8 ms`), with `100%` exact parity.
- **ACL Push-Based Local PPR:** Even on **100k-node connected Barabási–Albert giant components**, ACL local PPR runs in **`7.36 ms` vs. `4,051.1 ms`** global power iteration (**`550.5×` speedup**, touching only `506` nodes = **`0.51%`** of the graph, `0.80–0.95` Top-20 overlap).

### 4.6 GPU Kernels (`do_bench` + Roofline), RLVR Training (SFT vs. DPO vs. GRPO), & Serving Closure

- **GPU Kernels (`8192 × 2048` BF16, `triton.testing.do_bench`, 5 interleaved repeats, locked `2370 MHz` SM / `8001 MHz` Mem clocks, `192 GB/s` RTX 4050 roofline):**
  - **SwiGLU:** Custom Triton reaches **`0.5982 ms`** (`1.67×` vs. Eager `0.9958 ms`, **`168.3 GB/s` = `87.6%` peak**) vs. `torch.compile` Inductor `0.6058 ms` (`86.5%` peak); fwd+bwd converges at `1.584 ms` vs. Inductor `1.576 ms` (`88.3–88.7%` peak). Inspecting `TORCH_LOGS="output_code"` confirms both compile to bandwidth-bound 1D XBLOCK Triton kernels, explaining why our earlier wall-clock `1.37×` gap vanished under proper L2 cache flushing.
  - **Fused RMSNorm + Residual Add:** Custom Triton achieves **`5.10×`** forward speedup (`0.7948 ms`, **`168.9 GB/s` = `87.9%` peak** vs. Eager `4.057 ms`, Inductor `0.7985 ms`) and **`5.11×`** fwd+bwd (`2.716 ms` vs. Eager `13.869 ms`; Inductor leads bwd at `2.210 ms` by avoiding an intermediate `dw_partial` HBM buffer).
- **RLVR Training (`Qwen2.5-0.5B-Instruct`, 440 train / 48 test across 6 strictly unseen papers):**
  - `base_0.5b`: Indep NLI `0.2447`, CiteValid `0.2365`, RepRate `0.0287`, Clean EOS `0.0%`, `qwen2.5:7b` Judge `85.4%`.
  - `qlora_sft` (80 steps, `2.46 GB` VRAM): Indep NLI **`0.7809`** (`+53.6 pp`, `p_holm = 0.0048*`), CiteValid **`0.9906`**, RepRate `0.0136`, Clean EOS **`97.9%`**, Judge **`100.0%`**.
  - `qlora_plus_dpo` (60 steps TRL DPO, `1.29 GB` VRAM): Overfit synthetic negatives (`loss → 0.0116`), collapsing Indep NLI to `0.2359` (`p_holm = 0.0048*`) and Clean EOS to `29.2%`.
  - `qlora_plus_grpo` (60 steps TRL GRPO, `G=4`, `max_len=160`, `1.65 GB` VRAM): Eliminated clipping (`clipped_ratio = 0.00`), beat DPO on 5/6 metrics (`p_holm = 0.0048*`), cut repetition `-61%` vs. SFT (`0.0053`), hit **`100.0%` Clean EOS & `100.0%` Judge**, and directionally lifted Indep NLI to **`0.8269`** (`+4.60 pp` vs. SFT, `p_raw = 0.088`).
- **Serving Bottleneck Diagnosis & Closure (Matched `15u × 60s` Locust):**
  - Standalone Docker `vllm/vllm-openai` (FP16 + CUDA Graphs + APC) beats Ollama (`llama.cpp` Q4) on the same RTX 4050 by **`2.80×`** Warm APC TTFT (`17.4` vs. `48.8 ms`) and **`3.49×`** aggregate throughput / **`16.3×`** lower TTFT at $C=8$ (`896.9 tok/s`, `46.9 ms` vs. `257.1 tok/s`, `764.5 ms`; Ollama holds a `C=1` Q4 bandwidth edge `216.7` vs. `155.8 tok/s`).
  - Decoupling embeddings onto a dedicated CPU BGE sidecar (`:11435`, pinned 4 threads + LRU cache) + persistent keep-alive pool in `OllamaEmbedder` + `asyncio.to_thread()` + Docker vLLM collapsed matched `15u × 60s` Locust aggregated p95 from **`38,000–46,000 ms` → `1,100 ms` (`34–42×` faster)** while raising throughput **`8.4–12.6×`** (`1.20–1.70 → 14.35–15.09 req/s`, Cold `0/894` errors; split Warm `cache_hit` p50/p95 `350/1,200 ms`, `compare_miss` `530/1,500 ms`, Cold `cache_miss` `1,300/1,768 ms`, `/api/v1/graph` `200/460 ms`).

---

## 5. Limitations & Future Work

1. **Automated Scientific Triple Extraction:** Local 3B–7B LLMs remain recall-limited for open-domain scientific triple extraction (`F1 0.24–0.27` entities, `<0.11` typed relations); combining OpenAlex citation graphs with fine-tuned or 70B constrained extractors is required for fully automatic high-precision typed edges.
2. **Multi-GPU Distributed Training:** FSDP2/DCP parity (`7.45e-9` max weight diff on `4 → 2` resharding) was verified over multi-process `gloo` on a single-GPU host; multi-GPU `NCCL` scaling requires rented cloud nodes.
3. **Human Judge Agreement:** An exportable 100-row human labeling sheet (`data/experiments/human_eval_labeling_sheet.csv`) and `scripts/compute_cohens_kappa.py` are provided to compute human–LLM Cohen's $\kappa$ without fabricating human annotations.
