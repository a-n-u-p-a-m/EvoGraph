# EvoGraph: Empirical Evaluation of Dual-Level GraphRAG, Local Graph Algorithms, GPU Kernels, RLVR Alignment, and Production Serving

**Technical Report (Workshop-Paper Format)** · **Code & Reproduction:** `Makefile` / `scripts/reproduce_all.py` · **Committed Raw Artifacts:** `data/experiments/` · **Hardware:** Single NVIDIA GeForce RTX 4050 Laptop GPU (`6,141 MiB` VRAM, Ada SM 8.9, `192 GB/s` theoretical GDDR6 peak bandwidth), Windows 11 + Docker Desktop (`nvidia-container-runtime`), `$0` cloud spend.

---

## Abstract

Retrieval-Augmented Generation (RAG) over scientific corpora frequently breaks down on multi-hop queries spanning disconnected subfields, yet many GraphRAG claims rely on circular graph-path benchmarks, unequal context budgets, unvectorized baselines, or confounded serving comparisons. We present **EvoGraph**, an end-to-end dual-level GraphRAG and production serving platform, and subject every subsystem to rigorous ablations and falsification tests. Across **three public multi-hop pooled distractor corpora** (`HotpotQA`, `2WikiMultiHopQA`, `MuSiQue`, `n=200` dev questions each over `6,360` pooled Wikipedia passages—*not* full Wikipedia), a **purely auto-built 300-paper OpenAlex citation/concept graph** (`445` nodes, `2,258` real edges) tested with **non-circular single-endpoint citation-chain and title-free abstract-synthesis suites**, and a **150-question curated corpus**, our experiments yield five sharp empirical conclusions:
1. **Structural Retrieval Is Regime-Dependent:** On the 300-paper graph, shortest-path stitching accounts for `+10.6 pp` of the `+12.0 pp` gain over HippoRAG on two-endpoint queries (`0.779` vs `0.659`), but **hurts `-5.0 pp`** on title-free abstract synthesis (`0.633` vs `0.683` without stitching). On public Wikipedia mention graphs, `83.3–91.8%` of Tarjan bridges are degree-1 dead-end pendants; filtering out pendant bridges and noisy stitching recovers `+2.0 pp` on MuSiQue `B=5` (`0.556`) and achieves the highest score at `B=10` (`0.661`, `+3.5 pp` over BM25+Dense, `+1.1 pp` over HippoRAG), while HippoRAG ties/leads HotpotQA (`0.930` vs `0.925`) and LightRAG wins 2Wiki `B=5` (`0.899`).
2. **Graph-Size-Independent Local PPR:** Andersen–Chung–Lang (ACL) local push PPR touches only `~506` nodes (`0.51%` of a `100k`-node connected Barabási–Albert graph) in `6.45 ms`, staying nearly flat as `N` grows and crossing over vectorized C-backed `scipy.sparse` CSR power iteration (`1.19 → 28.47 ms`) around `N ≈ 50k` to **`4.42×` faster at `100k`** (`0.80–0.95` Top-20 overlap).
3. **Custom Triton Kernels Beat `torch.compile` Inductor on Backward:** Under `triton.testing.do_bench` (5 interleaved repeats, locked `2370 MHz` clocks), our Fused RMSNorm+Residual kernel reaches **`89.1%` of peak memory bandwidth** on FWD (`0.785 ms`, matching Inductor's `0.789 ms`), and upgrading backward to a **64-block persistent grid-strided two-stage SRAM reduction** (`128×` smaller HBM write) cuts FWD+BWD `-29.4%` (`2.72 → 1.921 ms`, `81.9%` peak), **beating Inductor (`2.220 ms`, `70.9%` peak) by `15.6%` (`1.156×`)**.
4. **Independent RLVR Evaluation & Fixed On-Policy DPO:** Evaluated on a `336/36/48` paper-disjoint split using unseen **`FacebookAI/roberta-large-mnli`**, a strict continuous `1–5` `qwen2.5:7b` rubric, and **paper-level cluster bootstrap**, QLoRA SFT drives the cluster-significant leap over Base (`0.239 → 0.803` RoBERTa-NLI `p < 0.01`, Judge `3.90 → 4.29` `p = 0.030`, EOS `0% → 100%`). Replacing synthetic negatives with on-policy SFT-sampled pairs + $\beta$-sweep fixes DPO collapse (`0.793` NLI, `97.9%` EOS); online GRPO achieves the best overall operating point (`0.814` NLI, `95.8%` $\ge 4$, `0.0049` repetition, `100%` EOS), though incremental post-SFT deltas are non-significant under cluster resampling.
5. **Deconfounded 4-Way Production Serving Ablation:** Isolating each change at matched `15u × 60s` Locust load shows embedding decoupling alone at matched 3B (`Ollama 3B + CPU BGE`) raises warm RPS `3.3×` (`1.70 → 5.65`) and unblocks `cache_hit` (`370 ms` p50) while uncached misses stay at `31–43 s`; switching Ollama → vLLM at matched `3B-AWQ` lifts cold RPS `2.7×` (`2.75`) and cuts uncached miss p95 `1.7–2.5×` (`24.9 s` / `13.0 s`); downsizing `3B-AWQ → 0.5B` reaches `15.09 / 14.35 req/s` and `1.5–1.8 s` miss tails **at a `3×` drop in strict $\ge 4$ answer quality (`30.0% → 10.0%` across 40 live queries)**, empirically motivating Small-to-Large cascade routing.

---

## 1. System Architecture & Methods

- **Dual-Level GraphRAG & Structural Indexing:** Neo4j 5.24 stores typed `:Entity`, `:Chunk`, and `:Claim` nodes; Redis 7.4 Streams handles asynchronous ingestion; PostgreSQL 16 persists Human-in-the-Loop (HITL) conflict checkpoints. Retrieval fuses dense BGE and BM25 rankings via Reciprocal Rank Fusion (`rrf_k = 30`), runs Andersen–Chung–Lang (ACL) push-based local PPR (`compute_local_ppr_acl`), and maintains a stateful `IncrementalTarjanIndex` updating bridges and articulation points strictly over touched connected components ($O(|V_c|+|E_c|)$).
- **Guardrails & Safe Caching:** Two-tier regex + `ProtectAI/deberta-v3-base-prompt-injection-v2` scans both queries and retrieved PDF chunks (`filter_retrieved_chunks`); deterministic `CypherASTValidator` enforces read-only Cypher; `compute_relevance_abstention_score()` shares the exact calibration scorer with production `HotPathQueryService`; Redis semantic cache keys include temporal/relation filters and a directional subject/object guard (`0/5` reversed-relation collisions).
- **Custom Triton Kernels:** BF16 Fused SwiGLU (`swiglu_triton.py`) and Fused RMSNorm + Residual Add (`rmsnorm_triton.py`) with a persistent 64-group grid-strided SRAM reduction backward pass (`[64, 2048]` FP32 partial buffer vs. naive `[8192, 2048]`).
- **RLVR Post-Training:** 4-bit NF4 QLoRA (`r=16, alpha=32`) on `Qwen/Qwen2.5-0.5B-Instruct` comparing Base, SFT, on-policy tuned TRL `DPOTrainer` ($\beta \in \{0.1, 0.3, 0.5\}, \text{lr}=1\text{e-}5$), and online TRL `GRPOTrainer` ($G=4$, `max_completion_length=160`) using a verifiable NLI + citation-validity + 3-gram repetition + EOS reward.

---

## 2. Main Experimental Results

### 2.1 Non-Circular 300-Paper OpenAlex Graph & Component Ablation (`B = 8`)
*Artifact:* `data/experiments/audit3_noncircular_and_pendant_exact.json`

| Method (`B = 8`, `445` nodes, `2,258` real edges) | Two-Endpoint BFS (`n=120`) Recall / AllHit | Single-Endpoint Citation Chain (`n=100`, unseen gold) | Title-Free LLM Abstract Synthesis (`n=60`) |
|---|---:|---:|---:|
| `vector_only` | `0.436` / `2.5%` | `0.131` / `0.0%` | `0.575` / `28.3%` |
| `bm25_dense_rrf` | `0.601` / `3.3%` | `0.128` / `0.0%` | `0.675` / `38.3%` |
| `lightrag_dual` | `0.529` / `10.8%` | **`0.712` / `34.0%`** | `0.508` / `21.7%` |
| `hipporag_ppr` | `0.659` / `22.5%` | `0.370` / `5.0%` | `0.658` / `35.0%` |
| `evograph_full` | **`0.779` / `56.7%`** | `0.421` / `7.0%` | `0.633` / `31.7%` |
| `ablation_no_path_stitching` | `0.673` / `25.0%` | `0.342` / `5.0%` | **`0.683` / `38.3%`** |
| `ablation_no_bridge_weight` | `0.771` / `55.0%` | `0.421` / `7.0%` | `0.633` / `31.7%` |

Path stitching accounts for `+10.6 pp` of the `+12.0 pp` two-endpoint gain over HippoRAG (the dense 300-paper graph contains only `2` Tarjan bridges, both degree-1 pendants), yet **hurts `-5.0 pp`** on title-free abstract synthesis where seeds are noisy. On single-endpoint citation chains (gold = unseen cited ancestor papers), flat text fails (`0.128`), PPR recovers `+24–29 pp`, and LightRAG's direct 1-hop neighbor expansion wins (`0.712`).

### 2.2 Public Pooled Distractor Multi-Hop Benchmarks & Degree-1 Pendant Bridge Test
*Artifacts:* `data/experiments/tier2_public_benchmarks_exact.json`, `data/experiments/audit3_noncircular_and_pendant_exact.json`

Across `6,360` pooled distractor passages (`200` dev questions per dataset, *not* full Wikipedia), **`83.3%` (HotpotQA), `86.2%` (2Wiki), and `91.8%` (MuSiQue)** of Tarjan bridges are degree-1 dead-end pendants ($\min(\deg(u),\deg(v)) = 1$).

| Pooled Distractor Dataset (`n=200`) | Budget | `bm25_dense_rrf` | `lightrag_dual` | `hipporag_ppr` | `evograph_all_bridges` | `evograph_non_pendant_no_stitch` |
|---|---:|---:|---:|---:|---:|---:|
| **HotpotQA** (`1,977` passages) | `B=5 / B=10` | `0.865 / 0.948` | `0.840 / 0.978` | **`0.930 / 0.995`** | `0.925 / 0.993` | `0.923 / 0.988` |
| **2WikiMultiHopQA** (`1,430` passages) | `B=5 / B=10` | `0.700 / 0.751` | **`0.899`** / `0.941` | `0.864` / **`0.983`** | `0.870` / **`0.983`** | `0.861 / 0.981` |
| **MuSiQue** (`2,953` passages) | `B=5 / B=10` | `0.518 / 0.627` | `0.500 / 0.645` | `0.554 / 0.651` | `0.535 / 0.653` | **`0.556 / 0.661`** |

- **Separate 50-Failure Taxonomies:**
  - *Internal curated corpus (`B=8`):* `64.0%` budget truncation, `24.0%` missed hop, `8.0%` LLM synthesis error, `4.0%` wrong seed.
  - *Public MuSiQue + HotpotQA (`B=5`):* `50.0%` budget truncation (`25/50`), **`38.0%` missing entity-mention edge (`19/50`)**, `6.0%` wrong seed (`3/50`), `6.0%` missed hop ranking (`3/50`).

### 2.3 Graph Algorithms at Scale: ACL Local PPR vs. `scipy.sparse` & Incremental Tarjan
*Artifacts:* `data/experiments/audit3_acl_vs_scipy_ppr_exact.json`, `data/experiments/tier1_tarjan_and_acl_ppr_exact.json`

- **ACL Local Push PPR (`BA, m=2`):** Latency stays flat (`2.40 → 4.57 → 6.89 → 6.45 ms` across `10k → 25k → 50k → 100k`), touching only **`506` nodes (`0.51%`)** at `100k` with `0.80–0.95` Top-20 overlap vs. exact global PPR. Vectorized `scipy.sparse` CSR power iteration (`20` iters) grows `24×` (`1.19 → 3.25 → 6.60 → 28.47 ms`), crossing over near `N = 50k` (`0.96×`) to **`4.42×` ACL speedup at `N = 100k`**.
- **Incremental Tarjan:** Scales linearly with affected component size on a `50k` multi-community graph (`1,040×` at $|V_c|=50$, `60.5×` at `1,000`, `3.7×` at `15,000`; `778×` / `32×` / `1.5×` on component merges, `100%` parity), and candidly saturates at `0.81×` on a single `100k` giant component.

### 2.4 Custom Triton GPU Kernels (RTX 4050 `192 GB/s` Roofline)
*Artifact:* `data/experiments/tier1_and_tier5_kernels_exact.json`

| Kernel (`[8192, 2048]` BF16, `do_bench`, 5 repeats) | Eager (ms) | `torch.compile` Inductor (ms / % Peak) | **Custom Triton (ms / % Peak)** | **vs. Inductor** |
|---|---:|---:|---:|---:|
| SwiGLU — FWD | `0.993` | `0.608` (`86.3%`) | **`0.596` (`88.0%`)** | `1.019×` |
| SwiGLU — FWD+BWD | `2.736` | `1.576` (`88.7%`) | `1.577` (`88.7%`) | `0.999×` |
| RMSNorm + Residual — FWD | `4.056` | `0.789` (`88.6%`) | **`0.785` (`89.1%`)** | `1.005×` |
| **RMSNorm + Residual — FWD+BWD** | `13.876` | `2.220` (`70.9%`) | **`1.921` (`81.9%`)** | **`1.156×` (+15.6%)** |

Eliminating the `64 MB` `[8192, 2048]` FP32 `dw_partial` HBM buffer + `dx.clone()` via a 64-block persistent grid-strided SRAM reduction (`512 KB` HBM write) cut FWD+BWD from `2.72 → 1.921 ms` (`-29.4%`), beating Inductor by `15.6%`.

### 2.5 RLVR Post-Training (`roberta-large-mnli`, Cluster Bootstrap, & Tuned On-Policy DPO)
*Artifact:* `data/experiments/audit3_rlvr_roberta_cluster_dpo_exact.json`

| Stage (`48` Held-Out Qs, `4` Unseen Paper Clusters) | **RoBERTa-Large-MNLI** | **Qwen2.5-7B (1–5)** | **Strict $\ge 4$** | **Cite Valid** | **3-gram Rep** | **Clean EOS** |
|---|---:|---:|---:|---:|---:|---:|
| `base_0.5b` | `0.239` | `3.896` | `43.8%` | `0.252` | `0.0333` | `0.0%` |
| `qlora_sft` | `0.803` | `4.292` | `91.7%` | `0.896` | `0.0059` | `100.0%` |
| `qlora_plus_dpo_tuned` (on-policy, $\beta=0.5$) | `0.793` | `4.323` | `91.7%` | **`0.948`** | `0.0119` | `97.9%` |
| **`qlora_plus_grpo`** (online RLVR, G=4) | **`0.814`** | **`4.323`** | **`95.8%`** | `0.938` | **`0.0049`** | **`100.0%`** |

Under paper-level cluster bootstrap, `qlora_sft` vs `base_0.5b` is strongly significant across all metrics (`+0.564` RoBERTa-NLI `p_holm < 0.01`, `+0.396` Judge `p_holm = 0.030`, `-82.3%` rep `p_holm < 0.01`, `+100 pp` EOS `p_holm < 0.01`). Once on-policy sampling + $\beta$-sweep fixes DPO's earlier collapse, online GRPO holds the best operating point across metrics, though incremental post-SFT deltas do not clear `p < 0.05` under cluster resampling (`GRPO vs SFT`: `p_clust = 0.623`; `GRPO vs DPO`: `p_clust = 0.243`).

### 2.6 Controlled 4-Way Production Serving Ablation & 0.5B vs. 3B-AWQ Quality
*Artifacts:* `data/experiments/matched_locust_exact.json`, `data/experiments/audit3_serving_ablation_3b_exact.json`, `data/experiments/tier5_serving_bottleneck_fixed_locust_exact.json`

| Config (`15u × 60s` Matched Locust) | Cold RPS | Cold `[cache_miss]` p50 / p95 | Warm RPS | Warm `[cache_hit]` p50 / p95 | Warm `[compare_miss]` p95 |
|---|---:|---:|---:|---:|---:|
| **A:** Ollama `3B` + Ollama GPU Embed | `1.20` | `~35 s / ~44 s` | `1.70` | GPU-serialized (`~46 s` tail) | `~46,000 ms` |
| **B:** Ollama `3B` + **CPU BGE Sidecar** | `1.01` | `31,000 / 43,000 ms` | **`5.65`** | **`370 / 1,500 ms`** | `32,000 ms` |
| **C:** **vLLM `3B-AWQ`** + **CPU BGE Sidecar** | **`2.75`** | **`19,000 / 24,922 ms`** | `3.59` | `3,300 / 6,500 ms` (WSL2 CPU) | **`13,000 ms`** |
| **D:** **vLLM `0.5B` FP16** + **CPU BGE Sidecar** | **`15.09`** | **`1,300 / 1,768 ms`** | **`14.35`** | **`350 / 1,200 ms`** | **`1,500 ms`** |

On the 40 non-circular text-derived questions (`40/40` live LLM answers, `0` fallbacks), `Qwen2.5-3B-Instruct-AWQ` delivers **`3×` higher strict $\ge 4$ quality** than `0.5B` (`30.0%` vs `10.0%`, mean judge `2.788` vs `2.737`, RefCos `0.713` vs `0.705`, mean latency `4.41 s` vs `1.97 s`), quantifying the exact latency–quality trade-off that motivates EvoGraph's Small-to-Large cascade router.

---

## 3. Calibrated Abstention, Guardrails, & Limitations

- **Calibrated Abstention (`50` cal / `50` test):** Frozen $\tau^* = 0.32$ achieves Test `AURC = 0.1534` (matching oracle `0.1534`), `100.0%` coverage, `88.0%` abstention, `F1 = 0.936`.
- **Prompt Injection (`deepset/prompt-injections`, `n=662`):** `96.4%` precision (`1.0%` FPR), `40.7%` recall (`F1 = 0.572`); indirect PDF-chunk quarantine `100.0%` precision (`0/50` FP), `22.0%` recall.
- **Limitations:** (1) Automated triple extraction with local 3B–7B LLMs remains recall-limited (`0.24–0.27` entity F1, `<0.11` typed relation F1); (2) FSDP2/DCP parity (`7.45e-9` max weight diff on `4 → 2` resharding) is verified over single-node `gloo` rather than multi-GPU `NCCL`; (3) `data/experiments/human_eval_labeling_sheet.csv` and `scripts/compute_cohens_kappa.py` are provided for real human annotation without fabricating human $\kappa$ scores.
