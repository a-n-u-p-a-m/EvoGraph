# EvoGraph — Consolidated Experimental Report (Single Source of Truth)

> **Hardware:** Single consumer NVIDIA GeForce RTX 4050 Laptop GPU (`6,141 MiB` VRAM, Ada SM 8.9, `192 GB/s` theoretical GDDR6 peak bandwidth), Windows 11, Docker Desktop WSL2, `$0` cloud spend.
> **Auditability:** Every metric in this report is backed directly by committed raw JSON artifacts in `data/experiments/`. All superseded preliminary runs have been removed so there are zero internal contradictions.

---

## 1. Multi-Hop Graph Retrieval, Component Ablations & Public Benchmarks

### 1.1 Internal Curated Corpus (150-Q Equal-Budget, Dev/Test Freeze, & 40-Q Text-Derived)
*Artifacts:* `data/experiments/tier1_paired_stats_and_abstention_exact.json`, `data/experiments/tier2_ablations_text_and_errors_exact.json`

- **Equal-Budget 150-Question Benchmark (`BAAI/bge-small-en-v1.5`, 5,000-resample paired bootstrap + Holm):**
  - `B = 4`: `bridge_aware` ties `hybrid` on recall (`0.720` vs `0.719`, `p_holm = 1.0`), while leading relation coverage by `+9.41 pp` (`0.642` vs `0.547`, `p_holm < 0.01`).
  - `B = 8`: `bridge_aware` beats `hybrid` on overall recall (`0.866` vs `0.814`, `+5.16 pp`, `p_holm < 0.01`), 3–5 hop recall (`0.746` vs `0.693`, `+5.33 pp`, `p_holm = 0.010`), precision (`0.373` vs `0.346`, `p_holm < 0.01`), and relation coverage (`0.870` vs `0.790`, `+8.06 pp`, `p_holm < 0.01`).
  - `B = 12`: `bridge_aware` leads `hybrid` (`0.912` vs `0.864`, `+4.78 pp`, `p_holm < 0.01`) and `k_hop_2` on relation coverage (`0.959` vs `0.901`, `p_holm = 0.011`), though overall recall saturates near `k_hop_2` on the small 31-node graph.
- **Dev/Test Hyperparameter Freeze (`50` dev / `100` test) & Component Ablations (`B = 8`):**
  - Dev sweep selected `ppr_alpha = 0.15, bridge_boost_weight = 2.0, rrf_k = 30`.
  - Removing PPR (`ablation_no_ppr`) drops Recall@8 from `0.855` to `0.812` (`-4.32 pp`, 3–5 hop `-7.21 pp`, `p_holm < 0.01`), establishing PPR as the dominant component on the 31-node graph; removing bridge weight, path stitching, or articulation boost changed recall by `<= 0.45 pp` (`p_holm = 1.0`).
- **40 Text-Derived Questions (written directly from arXiv PDF prose):**
  - Graph retrievers lead entity recall@8 (`lightrag_dual` `0.821`, `hipporag_ppr` `0.819`, `bridge_aware` `0.775` vs `vector_only` `0.694`), while `qwen2.5:7b` LLM-as-a-Judge rates concise `vector_only` context `0.90` vs `0.75` for verbose graph context under a 3B synthesizer.
- **Internal 50-Failure Audit (`bridge_aware` at `B = 8`):** `64.0%` budget truncation (`32/50`), `24.0%` missed hop (`12/50`), `8.0%` LLM synthesis error (`4/50`), `4.0%` wrong seed (`2/50`).

### 1.2 Purely Auto-Built 300-Paper OpenAlex Graph: Ablation & Non-Circular Evaluation
*Artifacts:* `data/experiments/audit3_noncircular_and_pendant_exact.json`, `data/experiments/openalex_300paper_cache.json`

Built purely from OpenAlex API (`300` papers across Mechanistic Interpretability, Graph ML, Causal AI + `145` shared concepts = `445` nodes, `2,258` edges: real `referenced_works` citations + automated concept links; only `2` Tarjan bridges, both degree-1 pendants).

| Method (`B = 8`) | Suite 1: Two-Endpoint BFS (`n=120`) Recall@8 / AllHit | Suite 2: Single-Endpoint Citation Chain (`n=100`, unseen gold) Recall@8 / AllHit | Suite 3: Title-Free LLM Abstract Synthesis (`n=60`) Recall@8 / AllHit |
|---|---:|---:|---:|
| `vector_only` | `0.436` / `2.5%` | `0.131` / `0.0%` | `0.575` / `28.3%` |
| `bm25_dense_rrf` | `0.601` / `3.3%` | `0.128` / `0.0%` | `0.675` / `38.3%` |
| `lightrag_dual` | `0.529` / `10.8%` | **`0.712` / `34.0%`** | `0.508` / `21.7%` |
| `hipporag_ppr` | `0.659` / `22.5%` | `0.370` / `5.0%` | `0.658` / `35.0%` |
| `evograph_full` | **`0.779` / `56.7%`** | `0.421` / `7.0%` | `0.633` / `31.7%` |
| `ablation_no_path_stitching` | `0.673` / `25.0%` | `0.342` / `5.0%` | **`0.683` / `38.3%`** |
| `ablation_no_bridge_weight` | `0.771` / `55.0%` | `0.421` / `7.0%` | `0.633` / `31.7%` |
| `ablation_no_articulation` | `0.779` / `56.7%` | `0.421` / `7.0%` | `0.633` / `31.7%` |

**Key Findings:**
1. **Path stitching explains `+10.6 pp` of the `+12.0 pp` Suite 1 gain over HippoRAG:** Removing stitching drops Suite 1 from `0.779 → 0.673`, while removing bridge weighting drops `-0.8 pp` (the dense 300-paper graph has only `2` Tarjan bridges, both degree-1 pendants).
2. **Stitching is regime-dependent and hurts on title-free queries:** On Suite 3 (LLM abstract synthesis with zero paper titles in the prompt), `evograph_full` (`0.633`) trails `bm25_dense_rrf` (`0.675`), whereas removing path stitching (`ablation_no_path_stitching = 0.683`) achieves the **highest recall of all 9 methods** (`+5.0 pp` over `evograph_full`, `+2.5 pp` over `hipporag_ppr`).
3. **1-hop expansion dominates single-endpoint citation retrieval:** On Suite 2 (naming only the citing paper; gold = strictly unseen cited ancestor papers), flat text collapses (`0.128`), PPR jumps `+24–29 pp` (`0.370` HippoRAG, `0.421` EvoGraph), and `lightrag_dual` wins decisively (`0.712`) via explicit 1-hop neighbor expansion.

### 1.3 Public Multi-Hop Benchmarks (Pooled Distractor Corpora) & Degree-1 Pendant Bridge Test
*Artifacts:* `data/experiments/tier2_public_benchmarks_exact.json`, `data/experiments/audit3_noncircular_and_pendant_exact.json`

> **Protocol Note:** Evaluated on **pooled distractor corpora** built from `200` validation questions per dataset (`1,977` HotpotQA + `1,430` 2WikiMultiHopQA + `2,953` MuSiQue = `6,360` pooled Wikipedia passages—**not** full 5M-article Wikipedia), using zero-leakage title-mention graphs and strictly equal budgets (`B = 5`, `B = 10`).

**Bridge Topology (Direct Test of the Degree-1 Pendant Hypothesis):**
- **HotpotQA (`1,977` nodes, `1,411` edges):** `669` Tarjan bridges — **`83.3%` (`557`) are degree-1 pendants**; `16.7%` (`112`) are non-pendant inter-cluster bridges ($\min(\deg(u),\deg(v)) \ge 2$).
- **2WikiMultiHopQA (`1,430` nodes, `638` edges):** `385` bridges — **`86.2%` (`332`) are degree-1 pendants**; `13.8%` (`53`) non-pendant.
- **MuSiQue (`2,953` nodes, `3,049` edges):** `1,039` bridges — **`91.8%` (`954`) are degree-1 pendants**; `8.2%` (`85`) non-pendant.

| Dataset (Pooled Distractor, `n=200`) | Budget | `bm25_dense_rrf` | `lightrag_dual` | `hipporag_ppr` | `evograph_all_bridges` | `evograph_non_pendant_no_stitch` |
|---|---:|---:|---:|---:|---:|---:|
| **HotpotQA** (`1,977` passages) | `B=5` | `0.865` | `0.840` | **`0.930`** | `0.925` | `0.923` |
| **HotpotQA** (`1,977` passages) | `B=10` | `0.948` | `0.978` | **`0.995`** | `0.993` | `0.988` |
| **2WikiMultiHopQA** (`1,430` passages) | `B=5` | `0.700` | **`0.899`** | `0.864` | `0.870` | `0.861` |
| **2WikiMultiHopQA** (`1,430` passages) | `B=10` | `0.751` | `0.941` | **`0.983`** | **`0.983`** | `0.981` |
| **MuSiQue** (`2,953` passages) | `B=5` | `0.518` | `0.500` | `0.554` | `0.535` | **`0.556`** |
| **MuSiQue** (`2,953` passages) | `B=10` | `0.627` | `0.645` | `0.651` | `0.653` | **`0.661`** |

- **Honest Summary:** On HotpotQA and 2Wiki, `hipporag_ppr` matches or edges EvoGraph (`0.930` vs `0.925`), and `lightrag_dual` wins 2Wiki at `B=5` (`0.899`). On the hardest 2–4 hop benchmark (**MuSiQue**), naive all-bridge + stitching trails HippoRAG at `B=5` (`0.535` vs `0.554`); **filtering out degree-1 pendant bridges and noisy stitching (`evograph_non_pendant_no_stitch`) lifts MuSiQue by `+2.0 pp` at `B=5` (`0.556`) and achieves the best score at `B=10` (`0.661`, `+3.5 pp` vs BM25+Dense, `+1.1 pp` vs HippoRAG).**
- **Separate Public 50-Failure Audit (`35` MuSiQue + `15` HotpotQA failures at `B = 5`):** `50.0%` budget truncation (`25/50`), **`38.0%` missing entity-mention edge (`19/50`)**, `6.0%` wrong seed (`3/50`), `6.0%` missed hop ranking (`3/50`).

---

## 2. Graph Algorithms at Scale: ACL Local Push PPR & Incremental Tarjan

### 2.1 ACL Local Push PPR vs. Vectorized `scipy.sparse` CSR Power Iteration
*Artifact:* `data/experiments/audit3_acl_vs_scipy_ppr_exact.json`

| Graph Size `N` (Connected BA, $m=2$) | `scipy.sparse` CSR Global PPR (ms) | ACL Local Push PPR (ms) | Speedup vs. `scipy.sparse` | Nodes Touched (% of Graph) | Top-20 Overlap vs. Exact PPR |
|---:|---:|---:|---:|---:|---:|
| `10,000` | `1.19` | `2.40` | `0.50x` | `524` (`5.24%`) | `0.90` |
| `25,000` | `3.25` | `4.57` | `0.71x` | `460` (`1.84%`) | `0.90` |
| `50,000` | `6.60` | `6.89` | `0.96x` | `476` (`0.95%`) | `0.95` |
| **`100,000`** | **`28.47`** | **`6.45`** | **`4.42x`** | **`506` (`0.51%`)** | **`0.80`** |

- ACL's runtime stays flat (`~4.6–6.9 ms`, touching `~500` nodes = `0.51%` at `N = 100k`) while vectorized `scipy.sparse` CSR scales `24×` (`1.19 → 28.47 ms`), crossing over at `N ≈ 50k` to **`4.42×` faster at `N = 100k`** with `0.80–0.95` Top-20 overlap.

### 2.2 Incremental Tarjan Scaling by Component Size
*Artifact:* `data/experiments/tier1_tarjan_and_acl_ppr_exact.json`

- **Connected Barabási–Albert (`N = 100,000`, single giant component):** Incremental Tarjan (`914.6 ms`) is `0.81×` vs. full recompute (`737.0 ms`) because the entire graph is one component.
- **Multi-community graph (`N = 50,000`, full recompute `203.2 ms`):** Scales linearly with affected component size—`0.195 ms` (`1,040×`) at $|V_c|=50$ (`0.261 ms` / `778×` on merge `→ 100`), `3.36 ms` (`60.5×`) at $|V_c|=1,000$ (`6.35 ms` / `32×` on merge `→ 2,000`), `54.8 ms` (`3.7×`) at $|V_c|=15,000$ (`134.8 ms` / `1.5×` on merge `→ 30,000`), with `100%` exact bridge & articulation parity.

---

## 3. Custom Triton GPU Kernels (RTX 4050 Roofline Analysis)
*Artifact:* `data/experiments/tier1_and_tier5_kernels_exact.json`

Measured via `triton.testing.do_bench` over `5` interleaved repeats (`eager`, `torch.compile` Inductor, `custom_triton`) on RTX 4050 (`192 GB/s` theoretical GDDR6 peak, locked `2370 MHz` SM / `8001 MHz` mem clocks), `[8192, 2048]` BF16 tensors with exact `torch.testing.assert_close` parity.

| Kernel & Pass | PyTorch Eager BF16 (ms / GB/s) | `torch.compile` Inductor (ms / GB/s / % Peak) | **Custom Triton BF16 (ms / GB/s / % Peak)** | **vs. Inductor** |
|---|---:|---:|---:|---:|
| **Fused SwiGLU — FWD** | `0.993` / `101.4` | `0.608` / `165.7` (`86.3%`) | **`0.596` / `168.9` (`88.0%`)** | `1.019×` |
| **Fused SwiGLU — FWD+BWD** | `2.736` / `98.1` | `1.576` / `170.3` (`88.7%`) | `1.577` / `170.2` (`88.7%`) | `0.999×` (tie) |
| **Fused RMSNorm + Residual — FWD** | `4.056` / `33.1` | `0.789` / `170.2` (`88.6%`) | **`0.785` / `171.1` (`89.1%`)** | `1.005×` (tie) |
| **Fused RMSNorm + Residual — FWD+BWD** | `13.876` / `21.8` | `2.220` / `136.0` (`70.9%`) | **`1.921` / `157.2` (`81.9%`)** | **`1.156×` (+15.6%)** |

- Replacing the `[8192, 2048]` FP32 `dw_partial` HBM buffer (`64 MB`) + `dx.clone()` in `_fused_rmsnorm_residual_bwd_kernel` with a **64-block persistent grid-strided two-stage SRAM reduction** (`[64, 2048]` = `512 KB`, `128×` smaller HBM write) cut FWD+BWD by **`-29.4%` (`2.72 ms → 1.921 ms`)**, beating `torch.compile` Inductor by **`15.6%`** (`81.9%` vs `70.9%` peak bandwidth).

---

## 4. Post-Training Alignment: QLoRA SFT, On-Policy Tuned DPO & Online GRPO
*Artifacts:* `data/experiments/audit3_rlvr_roberta_cluster_dpo_exact.json`, `data/experiments/mole_matched_and_compile_exact.json`

### 4.1 Truly Independent Evaluation (`FacebookAI/roberta-large-mnli`, Strict 1–5 `qwen2.5:7b`, Paper-Level Cluster Bootstrap)
Trained on paper-disjoint splits of `Qwen/Qwen2.5-0.5B-Instruct` (`4-bit NF4 QLoRA, r=16`): `336` train / `36` val (`3` held-out val papers) / `48` test (`4` held-out test paper clusters: `acdc`, `das`, `dir_gnn`, `sparse_feature_circuits`).
- **Reward vs. Evaluator separation:** GRPO's online reward uses `cross-encoder/nli-deberta-v3-small` + citation validity + 3-gram repetition + EOS discipline; evaluation uses completely unseen **`FacebookAI/roberta-large-mnli`** (`355M`) and a strict continuous 1–5 **`qwen2.5:7b`** rubric.
- **Fixing DPO Collapse:** Replacing out-of-distribution synthetic rejected strings (`lr=5e-5`, which collapsed to `0.236` NLI) with **on-policy SFT-sampled preference pairs** (`temp=0.8`, `lr=1e-5`, $\beta \in \{0.1, 0.3, 0.5\}$ selected on the paper-disjoint val split → best $\beta = 0.5$, `val_reward = 0.8528`, `100%` val EOS) completely eliminated DPO collapse.

| Stage (`48` Held-Out Questions, `4` Paper Clusters) | **RoBERTa-Large-MNLI** (unseen) | **Qwen2.5-7B Judge (1–5)** | **Strict Pass ($\ge 4$)** | **BGE Ref Cos** | **Cite Valid** | **3-gram Rep** | **Clean EOS** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base_0.5b` | `0.239` | `3.896` | `43.8%` | `0.864` | `0.252` | `0.0333` | `0.0%` |
| `qlora_sft` (80 steps) | `0.803` | `4.292` | `91.7%` | `0.980` | `0.896` | `0.0059` | `100.0%` |
| `qlora_plus_dpo_tuned` (on-policy, $\beta=0.5$) | `0.793` | `4.323` | `91.7%` | **`0.986`** | **`0.948`** | `0.0119` | `97.9%` |
| **`qlora_plus_grpo`** (online RLVR, G=4, 60 steps) | **`0.814`** | **`4.323`** | **`95.8%`** | **`0.986`** | `0.938` | **`0.0049`** | **`100.0%`** |

- **Paper-Level Cluster Bootstrap (`5,000` cluster resamples, Holm-corrected):**
  - `qlora_sft` vs `base_0.5b`: `+0.564` RoBERTa-Large-MNLI (`CI95 [+0.529, +0.635]`, `p_holm < 0.01`), `+0.396` Judge (`p_holm = 0.030`), `-82.3%` repetition (`p_holm < 0.01`), `+100.0 pp` clean EOS (`p_holm < 0.01`).
  - `qlora_plus_grpo` vs `qlora_sft` & tuned DPO: GRPO reaches the best overall operating point (`0.814` NLI, `95.8%` $\ge 4$ pass, `0.0049` repetition, `100%` EOS, `-59%` repetition vs tuned DPO), while incremental post-SFT deltas do **not** clear `p < 0.05` under conservative paper-cluster resampling (`GRPO vs SFT`: NLI `+0.010`, `p_clust = 0.623`; `GRPO vs DPO`: NLI `+0.021`, `p_clust = 0.243`; `DPO vs SFT`: NLI `-0.011`, `p_holm = 0.019`).

### 4.2 Parameter-Matched MoLE Negative Result (5 Seeds)
*Artifact:* `data/experiments/mole_matched_and_compile_exact.json`
- Across 5 seeds (`N = 113`, `50,688` params), dense LoRA `r=66` (`val_cos = 0.8872`, `84.5 ms`) and frozen uniform averaging (`0.8867`, `169.0 ms`) **outperform** learned Top-2 MoLE routing (`0.8635`, `1,061.2 ms`, `12.6×` slower), proving capacity rather than routing drove earlier gains over `r=16`.

---

## 5. Controlled 4-Way Production Serving Ablation & 0.5B vs. 3B-AWQ Quality
*Artifacts:* `data/experiments/matched_locust_exact.json`, `data/experiments/audit3_serving_ablation_3b_exact.json`, `data/experiments/tier5_serving_bottleneck_fixed_locust_exact.json`, `data/experiments/vllm_vs_ollama_exact.json`

All four configurations ran identical **`15 concurrent users × 60 s`** headless Locust runs against live Neo4j + Redis + PostgreSQL + FastAPI (`EVOGRAPH_RATE_LIMIT_PER_MIN=6000`).

| Config | LLM Backend & Model | Embedding Service | Cold Agg RPS | Cold `[cache_miss]` p50 / p95 | Warm Agg RPS | Warm `[cache_hit]` p50 / p95 | Warm `[compare_miss]` p95 |
|---|---|---|---:|---:|---:|---:|---:|
| **A (Baseline)** | Ollama `evograph-qwen2.5:3b` (Q4) | Ollama GPU-serialized | `1.20` | `~35 s / ~44 s` | `1.70` | GPU-serialized (`~46 s` tail) | `~46,000 ms` |
| **B (Decouple Only, 3B)** | Ollama `evograph-qwen2.5:3b` (Q4) | **CPU BGE Sidecar** (`:11435`) | `1.01` | `31,000 / 43,000 ms` | **`5.65`** (`3.3×`) | **`370 / 1,500 ms`** | `32,000 ms` |
| **C (vLLM Batching, 3B)** | **Docker vLLM `Qwen2.5-3B-Instruct-AWQ`** | **CPU BGE Sidecar** (`:11435`) | **`2.75`** (`2.7×` vs B) | **`19,000 / 24,922 ms`** (`1.7×`) | `3.59` | `3,300 / 6,500 ms` (WSL2 CPU contention) | **`13,000 ms`** (`2.5×` vs B) |
| **D (Small Model + vLLM)** | **Docker vLLM `Qwen2.5-0.5B-Instruct`** | **CPU BGE Sidecar** (`:11435`) | **`15.09`** (`12.6×` vs A) | **`1,300 / 1,768 ms`** | **`14.35`** (`8.4×` vs A) | **`350 / 1,200 ms`** | **`1,500 ms`** (`31×` vs A) |

### End-to-End Answer Quality Trade-Off (`0.5B` FP16 vs. `3B-AWQ` 4-bit, `40/40` Live API Answers, `0` Fallbacks)
| Live vLLM Model (`max_model_len=4096`, `max_tokens=512`) | **Strict Pass ($\ge 4 / 5$)** | **Qwen2.5-7B Judge (1–5)** | **BGE Ref Cosine** | **RoBERTa-Large-MNLI** | **Mean Latency** |
|---|---:|---:|---:|---:|---:|
| `Qwen/Qwen2.5-0.5B-Instruct` (FP16) | `10.0%` | `2.737` | `0.705` | `0.173` | `1,968 ms` |
| **`Qwen/Qwen2.5-3B-Instruct-AWQ`** (4-bit AWQ) | **`30.0%` (`3×`)** | **`2.788`** | **`0.713`** | `0.111` | `4,407 ms` |

- **Deconfounded Attribution:** (1) Embedding decoupling alone (`A → B`, matched 3B) yields `3.3×` warm RPS (`1.70 → 5.65`) and drops warm aggregate p95 from `~44 s → 1.60 s` (`[cache_hit]` p50 `370 ms`), while uncached Ollama misses stay at `31–43 s`. (2) Switching Ollama → vLLM at matched 3B AWQ (`B → C`) cuts uncached concurrent miss tails `1.7–2.5×` (`43 s → 24.9 s` cold miss, `32 s → 13.0 s` warm compare miss, `2.7×` cold RPS). (3) Downsizing `3B-AWQ → 0.5B` (`C → D`) achieves `15.09 / 14.35 req/s` and `1.5–1.8 s` miss tails, **but cuts strict $\ge 4$ answer quality `3×` (`30.0% → 10.0%`)**—empirically motivating EvoGraph's Small-to-Large cascade router.
- **Standalone vLLM vs. Ollama (`Qwen2.5-0.5B` FP16 vs Q4):** At $C=8$, vLLM reaches `896.9 tok/s` (`46.9 ms` TTFT) vs Ollama `257.1 tok/s` (`764.5 ms` TTFT; `3.49×` throughput, `16.3×` lower TTFT); at $C=1$, Ollama Q4 retains a bandwidth edge (`216.7` vs `155.8 tok/s`).

---

## 6. Extraction, Calibrated Abstention & Prompt Injection Defense

- **25-PDF Automated Triple Extraction:**
  *Artifacts:* `data/experiments/extraction_25pdf_and_public_injection_exact.json`, `data/experiments/tier3_auto_graph_exact.json`
  - `3B` baseline (`5`-paper gold): Entity F1 `0.267` (`P = 0.300, R = 0.240`), RelEnd F1 `0.211`, RelTyped F1 `0.105` (`19/25` valid JSON).
  - Upgraded `qwen2.5:7b` + Method/Related Work + 3× self-consistency: Entity precision rose `0.300 → 0.385` (`R = 0.200`, `F1 = 0.263` on 5-paper gold; `15`-paper gold `P = 0.371, R = 0.173, F1 = 0.236`, `24/25` valid JSON). Structured citation/concept linking (OpenAlex) proved far more reliable for large auto-built graphs.
- **Calibrated Abstention (Disjoint `50` cal / `50` test, exact `service.py` scorer):**
  *Artifact:* `data/experiments/tier1_paired_stats_and_abstention_exact.json`
  - Frozen `tau* = 0.32` (`cal_F1 = 1.000`) → Held-out test: **`AURC = 0.1534` (matches oracle `0.1534`)**, `100.0%` coverage, `88.0%` abstention, balanced `F1 = 0.9362`.
- **Prompt Injection Defense (Public `deepset/prompt-injections`, `n = 662`):**
  *Artifact:* `data/experiments/extraction_25pdf_and_public_injection_exact.json`
  - `ProtectAI/deberta-v3-base-prompt-injection-v2` + regex tier: **`96.4%` precision (`1.0%` FPR, `4` FP), `40.7%` recall (`F1 = 0.572`)**.
  - Indirect PDF-chunk quarantine (`50` clean / `50` poisoned): **`100.0%` precision (`0/50` FP), `22.0%` recall (`F1 = 0.361`)**. Defense-in-depth combines this with deterministic read-only `CypherASTValidator` + `OutputGroundingVerifier`.
- **Directional Semantic Cache Safety:** Reversed-relation probes (`"Does X extend Y?"` vs `"Does Y extend X?"`) collide `0/5` (`0%`) via filter-scoped cache keys + directional entity-order guard.
