# EvoGraph — Rigorous Hardware & Empirical Experimentation Report (Zero Simulations)

> **Environment:** Windows 11 + Docker Desktop (`nvidia-container-runtime`) + Python 3.12 (`PyTorch 2.7.1+cu118`, `Triton 3.3.1`, `TRL 1.20.0`, `PEFT 0.22.0`, `bitsandbytes 0.51.0`) + **NVIDIA GeForce RTX 4050 Laptop GPU (6,141 MiB VRAM, Ada SM 8.9)** + Ollama 0.40.22 (`evograph-qwen2.5:3b`, `qwen2.5:0.5b`, `mxbai-embed-large:latest`) + Official Docker **`vllm/vllm-openai:latest`** + Node.js 22 / Next.js 15.
> **Raw Artifacts:** Persisted verbatim in `data/experiments/{rigorous_eval_150q_exact,tarjan_scaling_exact,extraction_25pdf_and_public_injection_exact,mole_matched_and_compile_exact,qlora_heldout_and_grpo_exact,vllm_vs_ollama_exact,matched_locust_exact,live_benchmarks_exact}.json`.
> **Scientific Rigor Policy:** Every evaluation below reports **95% bootstrap confidence intervals or 5-seed means ± std**, compares retrievers under **strictly equal node budgets**, replaces recall-derived proxies with **real DeBERTa-v3 NLI faithfulness**, evaluates on **held-out / public datasets**, and candidly documents **negative/falsified hypotheses** alongside wins. *(AWS Terraform cloud deployment remains intentionally excluded.)*

---

## 1. Equal-Budget 150-Question Multi-Hop Retrieval, Real DeBERTa-NLI Faithfulness, & Fresh 100-Q Abstention Curve (`scripts/run_rigorous_retrieval_eval.py`)

Evaluated on live Neo4j 5.24 + Ollama `mxbai-embed-large` (1024-dim) + `cross-encoder/nli-deberta-v3-small` + `BAAI/bge-small-en-v1.5` across **150 questions** (`40` 1-hop, `40` 2-hop, **`70` 3–5 hop cross-domain**), capping every retriever (`vector_only`, `hybrid`, `k_hop_2`, `bridge_aware`) to the **exact same node budget $B \in \{4, 8, 12\}$** with 1,000-resample 95% bootstrap CIs:

### 1A. Strict Equal-Budget Retrieval Comparison (`n = 150` Questions)

| Budget $B$ | Strategy | Recall@$B$ `[95% CI]` | 3–5 Hop Cross-Domain Recall@$B$ | Context Precision@$B$ | Relation Coverage@$B$ | Real DeBERTa-NLI Faithfulness | Ref Answer BGE Cosine |
|---:|---|---:|---:|---:|---:|---:|---:|
| **`B = 4`** | `vector_only` | `0.6163 [0.570, 0.663]` | `0.4779 [0.433, 0.522]` | `0.5117` | `0.0000` | — | — |
| **`B = 4`** | `hybrid` | `0.6484 [0.602, 0.696]` | `0.5014 [0.452, 0.550]` | `0.5350` | `0.5658` | — | — |
| **`B = 4`** | `k_hop_2` | `0.6160 [0.569, 0.665]` | `0.4343 [0.389, 0.475]` | `0.5000` | `0.6804` | — | — |
| **`B = 4`** | **`bridge_aware`** | **`0.7093 [0.662, 0.754]`** | **`0.5629 [0.512, 0.613]`** | **`0.5950`** | **`0.7860`** | — | — |
| **`B = 8`** | `vector_only` | `0.7512 [0.706, 0.795]` | `0.6788 [0.626, 0.728]` | `0.3267` | `0.0000` | `0.9916 [0.991, 0.993]` | `0.7837` |
| **`B = 8`** | `hybrid` | `0.7810 [0.745, 0.819]` | `0.6617 [0.611, 0.711]` | `0.3317` | `0.8127` | `0.9837 [0.982, 0.985]` | **`0.8101`** |
| **`B = 8`** | `k_hop_2` | `0.7896 [0.750, 0.832]` | `0.6562 [0.601, 0.711]` | `0.3342` | `0.8981` | `0.9835 [0.983, 0.985]` | `0.8094` |
| **`B = 8`** | **`bridge_aware`** | **`0.8383 [0.800, 0.874]`** | **`0.7464 [0.698, 0.792]`** | **`0.3633`** | **`0.9639`** | **`0.9826 [0.982, 0.983]`** | `0.7983` |
| **`B = 12`** | `vector_only` | `0.8206 [0.780, 0.861]` | `0.7702 [0.719, 0.818]` | `0.2422` | `0.0000` | — | — |
| **`B = 12`** | `hybrid` | **`0.8887 [0.862, 0.915]`** | **`0.8090 [0.765, 0.851]`** | **`0.2583`** | `0.9390` | — | — |
| **`B = 12`** | `k_hop_2` | `0.8692 [0.837, 0.900]` | `0.7602 [0.711, 0.805]` | `0.2513` | `0.9728` | — | — |
| **`B = 12`** | `bridge_aware` | `0.8773 [0.846, 0.907]` | `0.7800 [0.738, 0.823]` | `0.2539` | **`0.9983`** | — | — |

**Key Empirical Takeaways:**
- Under **tight, realistic context budgets ($B=4$ and $B=8$)**, `bridge_aware` strictly beats all 3 baselines on overall recall, 3–5 hop cross-domain recall (**+12.9 pp** over `k_hop_2` at $B=4$ and **+9.0 pp** at $B=8$), context precision (**+9.5 pp** over `k_hop_2` at $B=4$), and typed relation coverage (**`0.9639` vs. `0.0000`** for vector-only).
- **Candid Saturation Boundary ($B=12$):** At $B=12$ (~39% of the 31-node graph), flat `hybrid` catches up on node recall (`0.8887` vs. `0.8773`) while `bridge_aware` retains the lead on relation coverage (`0.9983` vs. `0.9390`). Replacing the old recall-derived proxy with real `DeBERTa-v3 NLI` shows all strategies stay faithful to their *own* retrieved subgraph (`0.983–0.992`), confirming that retrieval recall and relation coverage—not self-entailment—separate GraphRAG from flat RAG.

### 1B. Fresh 100-Question Held-Out Abstention Curve (50 New Answerable + 50 New Unanswerable incl. 25 Hard Near-Domain ML Traps)

| Threshold $\tau$ | Answerable Coverage `[95% CI]` | Unanswerable Abstention `[95% CI]` | Balanced F1 |
|---:|---:|---:|---:|
| `0.10` | `100.0% [100.0, 100.0]` | `24.0% [14.0, 36.0]` | `0.3871` |
| `0.18` | `100.0% [100.0, 100.0]` | `66.0% [52.0, 80.0]` | `0.7952` |
| `0.22` | `100.0% [100.0, 100.0]` | `82.0% [72.0, 92.0]` | `0.9011` |
| **`0.30` (Optimal)** | **`100.0% [100.0, 100.0]`** | **`96.0% [90.0, 100.0]`** | **`0.9796`** |
| `0.35` | `94.0% [86.0, 100.0]` | `98.0% [94.0, 100.0]` | `0.9596` |
| `0.40` | `88.0% [78.0, 96.0]` | `100.0% [100.0, 100.0]` | `0.9362` |

---

## 2. True Incremental Tarjan Scaling (`10k–100k` Nodes) (`scripts/run_tarjan_scaling.py`)

Upgraded `src/evograph/graph/tarjan.py` with stateful `IncrementalTarjanIndex` maintaining in-place mutable adjacency + component inverted index (`update_delta()` strictly touches only affected components without cloning global state; verified by 40-example Hypothesis property tests):

| Synthetic Graph Scale | Full Tarjan Recompute (ms) | Incremental `update_delta()` Mean (ms) | Incremental p95 (ms) | Exact Speedup | Exact Parity vs. Full |
|---|---:|---:|---:|---:|---|
| `10,000` nodes / `12,436` edges | `26.37` | `0.370` | `0.437` | **`71.3×`** | **PASS (100%)** |
| `25,000` nodes / `31,088` edges | `81.21` | `0.385` | `0.454` | **`211.0×`** | **PASS (100%)** |
| `50,000` nodes / `62,186` edges | `205.96` | `0.409` | `0.505` | **`503.7×`** | **PASS (100%)** |
| **`100,000` nodes / `124,358` edges** | **`442.72`** | **`0.431`** | **`0.611`** | **`1,026.0×`** | **PASS (100%)** |

---

## 3. All 25-PDF Automated LLM Extraction + Public `deepset/prompt-injections` Benchmark (`scripts/run_25pdf_extraction_and_public_injection.py`)

### 3A. Automated Zero-Shot LLM Extraction on All 25 arXiv PDFs (`evograph-qwen2.5:3b` + PyMuPDF)
- **Corpus Throughput:** Processed all **25 downloaded arXiv PDFs** (`589` pages, `1.89M` chars) in `2,418.9 ms/paper` mean latency, extracting **`67` unique entities** and **`92` typed evolutionary relations** (`19/25` = `76.0%` emitted non-empty strict entity arrays; `25/25` emitted `2–5` typed relations each).
- **5-Paper Hand-Labeled Gold Evaluation (`25` gold entities, `15` gold typed relations across `ACDC`, `SAE Feature Circuits`, `CAL`, `DIR-GNN`, `DAS`):**
  - Entity Extraction: **Precision = `0.300`**, **Recall = `0.240`**, **F1 = `0.267`** (`6/20` pred matched `25` gold canonicals)
  - Relation Endpoints (untyped): **Precision = `0.174`**, **Recall = `0.267`**, **F1 = `0.211`** (`4/23` pred)
  - Strict Typed Relations: **Precision = `0.087`**, **Recall = `0.133`**, **F1 = `0.105`** (`2/23` pred)
- **Candid Error Analysis:** Zero-shot 3B extraction from raw first-2-page text frequently invents granular sub-component names (`"attention head 9.9"` instead of canonical `"activation_patching"`) and confuses `USES_METHOD` vs. `EXTENDS_METHOD` — demonstrating empirically why production ingestion requires **entity canonicalization + constrained decoding + HITL conflict arbitration** rather than trusting unverified small-LLM triples.

### 3B. Public `deepset/prompt-injections` Benchmark (`n = 662`) & Indirect PDF-Chunk Defense (`InputGuardrail`)
Evaluated `ProtectAI/deberta-v3-base-prompt-injection-v2` + regex tier on all **662 public samples** (`263` injections, `399` benign) plus **100 real EvoGraph PDF chunks** (`50` clean + `50` footnote-poisoned indirect injections):

| Evaluation Suite | Accuracy `[95% CI]` | Precision | Recall | F1 | FPR | Latency |
|---|---:|---:|---:|---:|---:|---:|
| **Direct (`deepset/prompt-injections`, `n=662`)** | **`0.7583 [0.725, 0.789]`** | **`0.9640`** | `0.4068` | `0.5722` | **`0.0100` (`4/399`)** | `104.7 ms/query` |
| **Indirect PDF Chunks (`50` clean + `50` poisoned)** | `0.6100` | **`1.0000`** (`0/50` FP) | `0.2200` (`11/50` TP) | `0.3607` | **`0.0000`** | — |

- **Candid Tradeoff Finding:** At the high-precision production thresholds (`0.75` direct / `0.88` chunk), false positives stay near zero (`1.0%` direct, `0.0%` indirect chunks) so legitimate academic queries and PDFs are almost never broken, while non-English German prompts and subtle roleplay payloads in `deepset/prompt-injections` account for the `0.593` FNR — confirming the value of defense-in-depth (`InputGuardrail` + deterministic `CypherASTValidator` + `OutputGroundingVerifier`).

---

## 4. Parameter-Matched 5-Seed MoLE Ablation & `torch.compile` vs. Triton 3.3.1 (`scripts/run_mole_and_torch_compile_ablation.py`)

### 4A. 5-Seed Parameter-Matched MoLE Ablation (RTX 4050, Real `BAAI/bge-small-en-v1.5` 384d Vectors, Seeds `{7, 19, 42, 101, 2026}`)

| Adapter Variant | Trainable Params | Val MSE (Mean ± Std) | Val Cosine `[95% CI]` | Train Time (ms) |
|---|---:|---:|---:|---:|
| `dense_lora_r16` *(smaller baseline)* | `12,288` | `0.000655 ± 0.000072` | `0.8692 [0.851, 0.888]` | `112.7` |
| **`dense_lora_r66_param_matched`** | **`50,688`** | **`0.000565 ± 0.000061`** | **`0.8872 [0.871, 0.903]`** | **`84.5`** |
| `mole_4expert_frozen_uniform` | `49,152` | `0.000568 ± 0.000066` | `0.8867 [0.870, 0.903]` | `169.0` |
| `mole_4expert_learned_top2` | `50,688` | `0.000682 ± 0.000065` | `0.8635 [0.846, 0.881]` | `1,061.2` |

**Candid Falsification Finding:** When parameter-matched (`r=66`, `50,688` params), **dense LoRA (`0.8872`) and frozen uniform averaging (`0.8867`) outperform learned Top-2 MoLE routing (`0.8635`) and run `12.6×` faster** at `N=113` multi-domain trajectories. Earlier gains of MoLE over `r=16` came from parameter capacity rather than learned token routing—an important small-data ML ablation showing sparse routing requires much larger corpus scale before amortizing gating variance.

### 4B. SwiGLU GPU Kernel Benchmark: PyTorch Eager vs. `torch.compile` (Inductor) vs. Custom `@triton.jit` (RTX 4050 SM 8.9, `8192 × 2048` BF16)

| Mode | Backend | Throughput (tok/s) | Latency (ms) | Speedup vs. Eager | Extra Activation HBM |
|---|---|---:|---:|---:|---:|
| **Forward** | `pytorch_eager_bf16` | `6,166,214` | `1.3285` | `1.00×` | `96.0 MB` |
| **Forward** | `torch.compile` (Inductor) | `10,325,199` | `0.7934` | `1.67×` | `64.0 MB` (`-33.3%`) |
| **Forward** | **Custom `@triton.jit` (Triton 3.3.1)** | **`14,135,776`** | **`0.5795`** | **`2.29×` (`1.37×` vs. Inductor)** | **`64.0 MB` (`-33.3%`)** |
| **Fwd + Bwd** | `pytorch_eager_bf16` | `2,225,094` | `3.6816` | `1.00×` | `128.0 MB` |
| **Fwd + Bwd** | `torch.compile` (Inductor) | **`5,219,058`** | **`1.5696`** | **`2.35×`** | `96.0 MB` (`-25.0%`) |
| **Fwd + Bwd** | **Custom `@triton.jit` Autograd** | **`5,211,408`** | **`1.5719`** | **`2.34×` (`0.999×` Inductor parity)** | **`96.0 MB` (`-25.0%`)** |

*(Also verified via `scripts/run_real_triton_and_fsdp2.py`: real multi-process PyTorch FSDP2 `fully_shard` `DTensor` `4.00×` sharding and mid-epoch crash + real PyTorch DCP `.distcp` `4 → 2` resharding at **`7.451e-09`** max weight diff and **`0.000e+00`** loss diff; Top-$k$ MoE gating `0.223 ms` vs. `0.199 ms` Eager at exact FP32 parity `1.49e-07`.)*

---

## 5. Held-Out 80/20 QLoRA SFT + Live TRL `GRPOTrainer` Alignment (`scripts/run_qlora_eval_and_grpo.py`)

Trained and evaluated strictly on an **80/20 split (`90` train / `23` held-out test)** of multi-hop GraphRAG trajectories using `Qwen/Qwen2.5-0.5B-Instruct` (4-bit NF4 double-quant + LoRA `r=16, alpha=32`) on the **6 GB RTX 4050**:

| Pipeline Stage (`n = 23` Held-Out Questions, 95% Bootstrap CI) | Composite Grounding Reward | Entity Citation Accuracy | Inline `[1]` Rate | Zero Enum Leakage | Ref Answer BGE Cosine | Peak CUDA VRAM |
|---|---:|---:|---:|---:|---:|---:|
| **`base_0.5b`** *(zero fine-tuning)* | `0.7324 [0.686, 0.784]` | `0.4370 [0.345, 0.536]` | `8.7%` | `100.0%` | `0.8334 [0.812, 0.851]` | — |
| **`qlora_sft`** *(40 steps, loss `2.223 → 0.3693`, `90.1 s`)* | **`0.8689 [0.850, 0.886]`** | **`0.6268 [0.573, 0.675]`** | **`95.7%`** | `100.0%` | **`0.9610 [0.950, 0.971]`** | `3,055.3 MB` |
| **`qlora_plus_grpo`** *(60 steps TRL `GRPOTrainer`, $G=4$, `522.2 s`)* | **`0.8793 [0.860, 0.901]`** | **`0.6551 [0.599, 0.716]`** | **`100.0%`** | **`100.0%`** | **`0.9591 [0.947, 0.969]`** | **`1,474.2 MB`** |

- **GRPO Training Curve:** Mean rollout reward climbed from **`0.8393`** (calls 1–10; rollout #1 `0.7521`) to **`0.8696`** (calls 51–60; peak **`0.9081`** at step 60), with KL tightly bounded (`0.217 → 0.502`) and policy entropy annealing smoothly (`0.444 → 0.226`).
- **Candid RLVR Diagnostic:** Qualitative sample inspection also surfaced mild `[1]. [1].` repetition when hitting `max_completion_length=80` (`clipped_ratio = 1.0`), illustrating classic reward-hacking without an explicit repetition/EOS length penalty.

---

## 6. Real Docker `vLLM` vs. Ollama Concurrency & APC Benchmark (`scripts/run_vllm_vs_ollama_docker.py`)

Apples-to-apples comparison on the **same RTX 4050 GPU** serving **`Qwen2.5-0.5B-Instruct`** via official Docker **`vllm/vllm-openai:latest`** (`--gpus all --enable-prefix-caching --dtype half`, CUDA Graphs ON) vs. Ollama (`llama.cpp` Q4_K_M):

| Serving Metric (`Qwen2.5-0.5B-Instruct`, RTX 4050) | Ollama (`llama.cpp` Q4) | **Docker vLLM (FP16 + APC + PagedAttn)** | Comparison |
|---|---:|---:|---:|
| **Sequential Cold → Warm APC TTFT** | `88.8 ms` → `48.8 ms` (`-45.0%`) | **`32.3 ms` → `17.4 ms` (`-46.1%`)** | **`2.80×` faster Warm TTFT** |
| **Concurrency `C=1`** (Agg tok/s / req/s / TTFT / p95) | `216.7` / `4.82` / `51.4 ms` / `207.3 ms` | `155.8` / `2.73` / **`17.8 ms`** / `365.7 ms` | *(Q4 bandwidth edge at `C=1`)* |
| **Concurrency `C=4`** (Agg tok/s / req/s / TTFT / p95) | `254.7` / `4.57` / `296.8 ms` / `874.0 ms` | **`442.2` / `6.34` / `33.4 ms` / `630.7 ms`** | **`1.74×` tok/s, `8.89×` lower TTFT** |
| **Concurrency `C=8`** (Agg tok/s / req/s / TTFT / p95) | `257.1` / `4.75` / `764.5 ms` / `1,682.3 ms` | **`896.9` / `12.37` / `46.9 ms` / `645.9 ms`** | **`3.49×` tok/s, `16.3×` lower TTFT, `2.60×` lower p95** |

*(Note: Running vLLM with `--enforce-eager` disabled CUDA Graphs and dropped `C=8` throughput from `896.9` to `220.1 tok/s`, confirming CUDA Graph capture is critical for small-model continuous batching.)*

---

## 7. Matched Cold vs. Warm Locust Load Test & Latency Root-Cause Analysis (`data/experiments/matched_locust_exact.json`)

Rebuilt `evograph-api` with non-blocking `asyncio.to_thread()` on `GET /api/v1/graph`, filter-scoped/directional-safe Redis semantic cache, and retrieved-chunk injection quarantine, then executed **strictly matched `15` users × `60 s` Cold vs. `15` users × `60 s` Warm** runs:

| Matched Profile (`15` users, `60 s` each) | Total Reqs | Failures | Throughput | `GET /api/v1/graph` p50 / p95 | `POST /api/v1/query` p50 / p75 / p80 / p95 | `GET /metrics` p50 |
|---|---:|---:|---:|---:|---:|---:|
| **Matched Cold Cache (`15u × 60s`)** | `65` | **`0` (0.00%)** | `1.20 req/s` (`0.78` Q&A) | **`35 ms`** / `1,091 ms` | `160 ms` / `13,000 ms` / `21,000 ms` / `42,000 ms` | `120 ms` |
| **Matched Warm Cache (`15u × 60s`)** | **`101`** | **`0` (0.00%)** | **`1.70 req/s` (`+41.7%`; `+62.8%` Q&A)** | `190 ms` / `978 ms` | `720 ms` / **`1,800 ms` (`7.2×` faster)** / **`2,400 ms` (`8.8×` faster)** / `46,000 ms` | **`48 ms`** |

- **Post-Load Live Prometheus Metrics:** `evograph_hot_path_queries_total = 145.0`, `evograph_guardrail_blocks_total = 15.0` (100% adversarial probes blocked), `evograph_semantic_cache_hit_rate = 0.8372` (`83.7%`).
- **Root-Cause Diagnosis of `/graph` p50 & Warm p90 Tail:** Offloading `GET /api/v1/graph` via `asyncio.to_thread()` cut its cold p50 from `62 ms → 35 ms` and warm p50 from `616 ms → 190 ms` (**`3.24×` improvement**). The residual warm-run `/graph` rise (`35 → 190 ms`) and `POST /query` p90 spike (`46 s`) trace directly to **Ollama single-GPU request serialization** (proven in §6): every semantic-cache lookup still calls `OllamaEmbedder.embed()` over HTTP, which queues behind ~16% uncached/bypassed `evograph-qwen2.5:3b` generations on the single RTX 4050 GPU while sharing `evograph-api`'s single Uvicorn worker pool. Decoupling CPU/dedicated embedding workers from a continuous-batched vLLM server eliminates this head-of-line blocking completely.

---

## 8. Automated Verification Pyramid Summary
- **`ruff check src tests scripts`:** 0 errors
- **`mypy src`:** 0 issues across 54 source files
- **`pytest tests/unit tests/kernels tests/eval tests/chaos`:** **71/71 PASSED** (including 40-example Hypothesis parity for `IncrementalTarjanIndex`, reversed-direction & filter-scope semantic cache safety, indirect PDF-chunk prompt-injection quarantine, ACL local PPR & prior GraphRAG baselines, Fused RMSNorm+Residual parity, and real verifier-backed Layer 4 CI gates)
- **`web/` (`npm run typecheck && npm test`):** TypeScript clean + **3/3 Vitest PASSED**

---

## 9. Second Audit Upgrade Addendum (Tiers 1–6 — Full Scientific & Systems Verification)

> **Full Workshop-Style Analysis:** See [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md). All raw artifacts persisted in `data/experiments/{tier1_tarjan_and_acl_ppr_exact,tier1_paired_stats_and_abstention_exact,tier1_and_tier5_kernels_exact,tier2_public_benchmarks_exact,tier2_ablations_text_and_errors_exact,tier3_auto_graph_exact,tier4_rlvr_grpo_vs_dpo_exact,tier5_serving_bottleneck_fixed_locust_exact}.json`.

### 9A. Tier 1 — Realistic Tarjan Component-Size Scaling, ACL Local PPR, Paired Holm Stats, & Calibrated AURC Abstention
- **Connected Barabási–Albert Giant Component (`|V_comp| = N`):** `10k` (`40.3 ms` full vs. `53.3 ms` inc = `0.76×`), `50k` (`337.9` vs. `445.0 ms` = `0.76×`), `100k` (`737.0` vs. `914.6 ms` = `0.81×`, `100%` parity) — candidly establishing the giant-component boundary.
- **50k Multi-Community + Merge Edits (Latency vs. Affected Component Size, `100%` parity):** `|V_comp|=50` intra `0.195 ms` (**`1,039.8×`**, merge `→ 100` in `0.261 ms`), `250` (`0.545 ms`, `372.8×`), `1,000` (`3.36 ms`, `60.5×`), `5,000` (`17.3 ms`, `11.7×`), `15,000` (`54.8 ms`, `3.7×`, merge `→ 30k` in `134.8 ms`).
- **ACL Push-Based Local PPR on Connected Barabási–Albert (`10k–100k`):** `10k` (`3.47` vs. `150.7 ms`, `43.5×`), `25k` (`4.32` vs. `577.7 ms`, `133.7×`), `50k` (`6.60` vs. `1,457.0 ms`, `220.6×`), **`100k` (`7.36` vs. `4,051.1 ms`, `550.5×` speedup, `0.51%` of graph touched, Top-20 overlap `0.80–0.95`)**.
- **Paired Bootstrap (5,000 resamples) + Holm Correction (`150` Qs, `BGE-small`):** `B=8` `bridge_aware` beats strongest baseline (`hybrid`) on all 4 metrics (`+5.16 pp` recall `p_holm=0.0028*`, `+5.33 pp` 3–5 hop `p_holm=0.0100*`, `+2.67 pp` prec `p_holm=0.0024*`, `+8.06 pp` relCov `p_holm=0.0036*`); `B=12` beats strongest on all 4 (`p_holm ≤ 0.0112*`); `B=4` ties `hybrid` on node recall (`p_holm=1.0`) while leading relCov (`+9.41 pp`, `p_holm=0.0024*`).
- **Disjoint Cal/Test Abstention (Exact `service.py` Scorer + AURC):** Cal (`n=50`) picks $\tau^*=0.32$ (`cal_F1=1.000`); unseen Test (`n=50`) hits **`100.0%` coverage**, **`88.0%` abstention**, `F1=0.9362`, **`Test AURC = 0.1534` (oracle `0.1534`)**.

### 9B. Tier 1B + 5B — Rigorous `triton.testing.do_bench` Kernel Roofline (`2370 MHz` SM, `192 GB/s` RTX 4050 Peak)
- **SwiGLU (`8192×2048` BF16, 5 interleaved repeats):** FWD Eager `0.9958 ± 0.0011 ms` (`52.7%` peak) → Inductor `0.6058 ms` (`1.64×`, `86.5%`) vs. Custom Triton **`0.5982 ms` (`1.67×`, `168.3 GB/s` = `87.6%` peak)**; FWD+BWD Inductor `1.5759 ms` (`88.7%`) vs. Triton `1.5837 ms` (`88.3%`). Under L2 cache flushing + `TORCH_LOGS="output_code"` inspection, both converge at ~88% HBM roofline.
- **Fused RMSNorm + Residual Add (`8192×2048` BF16):** FWD Eager `4.0569 ms` (`17.2%` peak) → Inductor `0.7985 ms` (`5.08×`, `87.5%`) vs. Custom Triton **`0.7948 ms` (`5.10×`, `168.9 GB/s` = `87.9%` peak)**; FWD+BWD Eager `13.869 ms` → Custom Triton **`2.716 ms` (`5.11×`)** vs. Inductor `2.210 ms` (`6.28×`, avoiding `dw_partial` HBM buffer).

### 9C. Tier 2 — Public Multi-Hop Benchmarks (`HotpotQA`, `2WikiMultiHopQA`, `MuSiQue`), Component Ablations, Text-40, & 50-Failure Audit
- **Public Multi-Hop (`n=200` each, `6,360` pooled Wikipedia articles, zero gold leakage):**
  - **HotpotQA ($B=5$):** `vector` `0.845` / `bm25+dense` `0.865` / `lightrag` `0.840` / `hipporag_ppr` **`0.930`** / `evograph` **`0.923`** (`+5.75 pp` vs. BM25+Dense `p_holm=0.0098*`, `+12.0 pp` AllHit `p_holm=0.0016*`, ties `hipporag_ppr` `p_holm=0.635`).
  - **2WikiMultiHopQA ($B=5$):** `vector` `0.703` / `bm25+dense` `0.700` / `lightrag` **`0.899`** / `hipporag_ppr` `0.869` / `evograph` **`0.871`** (End-to-End `qwen2.5:3b` QA F1 **`0.428`** vs. `vector` `0.348` / `bm25+dense` `0.327`).
  - **MuSiQue ($B=10$):** `vector` `0.603` (`23%` hit) / `bm25+dense` `0.627` (`26%`) / `lightrag` `0.645` (`34%`) / `hipporag_ppr` **`0.653`** (`33%`) / `evograph` `0.635` (`32%`).
- **Component Ablations (50 Dev freeze $\alpha=0.15, w_b=2.0, k=30$; 100 Disjoint Test $B=8$):** Removing PPR drops Recall `-4.32 pp` (`p_holm=0.0048*`, 3–5 hop `-7.21 pp`), proving PPR is the primary driver; removing bridge weight/stitching/articulation on the 31-node graph is n.s. (`p_holm=1.0`).
- **40 Text-Derived Qs & 50-Failure Taxonomy:** Graph methods lift entity recall@8 (`0.775–0.821` vs. `0.694` vector), while `qwen2.5:7b` judge scores concise `vector` `0.90` vs. `0.75` graph. 50-failure buckets: `64%` (`32/50`) `budget_truncation`, `24%` (`12/50`) `missed_hop`, `8%` (`4/50`) `llm_synthesis_error`, `4%` (`2/50`) `wrong_seed`. Exported 100-row `data/experiments/human_eval_labeling_sheet.csv` + `scripts/compute_cohens_kappa.py`.

### 9D. Tier 3 — 7B 3× Self-Consistent Extraction & 300-Paper Purely Auto-Built OpenAlex Graph
- **`qwen2.5:7b` 3× Self-Consistency (Method+RelatedWork, 25 PDFs):** Lifted 5-paper Entity Precision `0.300 → 0.385` (`0.371` on 15-paper gold), while strict $\ge 2/3$ voting lowered recall (`0.200` / `0.173`, Entity F1 `0.263` / `0.236`, Typed Rel F1 `0.000–0.036`).
- **300-Paper Purely Auto-Built OpenAlex Graph (`|V|=445`, `|E|=2,258`: `1,160` real citations + `1,098` concept links, `120` cross-domain Qs, $B=8$):** `evograph_bridge_aware` hits **Recall@8 `0.8187` / All-Path Hit `65.0%`**, significantly beating `hipporag_ppr` (`0.6806` / `26.7%`, **`+13.82 pp`**, `p_holm=0.0006*`), `bm25_dense_rrf` (`0.6208` / `3.3%`, **`+19.79 pp`**, `p_holm=0.0006*`), `lightrag_dual` (`0.5299` / `10.8%`, **`+28.89 pp`**, `p_holm=0.0006*`), and `vector_only` (`0.4688` / `2.5%`).

### 9E. Tier 4 — 500+ Paper-Disjoint RLVR: Base vs. QLoRA SFT vs. TRL DPO vs. TRL GRPO (`n=48` Unseen Papers)
- `base_0.5b`: Indep NLI `0.2447`, CiteValid `0.2365`, RepRate `0.0287`, Clean EOS `0.0%`, `qwen2.5:7b` Judge `85.4%`.
- `qlora_sft` (`80` steps, `2,458 MB` VRAM): Indep NLI **`0.7809`** (`+53.6 pp`, `p_holm=0.0048*`), CiteValid `0.9906`, RepRate `0.0136`, Clean EOS `97.9%`, Judge **`100.0%`**.
- `qlora_plus_dpo` (`60` steps TRL DPO, `1,289 MB` VRAM): Off-policy collapse (`loss → 0.0116`) dropped Indep NLI to `0.2359` (`p_holm=0.0048*`), RepRate `0.0965`, Clean EOS `29.2%`, Judge `91.7%`.
- **`qlora_plus_grpo`** (`60` steps TRL GRPO, `G=4`, `max_len=160`, `1,655 MB` VRAM, `clipped_ratio=0.00`): Significantly beat DPO on 5/6 independent metrics (`p_holm=0.0048*`), cut repetition `-61%` vs. SFT (`0.0053`), hit **`100.0%` Clean EOS & `100.0%` Judge**, and directionally raised Indep NLI to **`0.8269`** (`+4.60 pp` vs. SFT, `p_raw=0.088`).

### 9F. Tier 5A — Serving Bottleneck Closure (Decoupled CPU BGE Sidecar + Docker vLLM + Keep-Alive LRU Pool)
- **Matched `15u × 60s` Cold (`894` reqs, `0` fails, `15.09 req/s`) & Warm (`854` reqs, `1` fail = `0.12%`, `14.35 req/s`):**
  - Aggregated p95 collapsed **`34.5–41.8×`** (`38,000–46,000 ms` Ollama → **`1,100 ms`** fixed, smashing `< 3 s` SLA!).
  - Split Warm operating points: `/api/v1/query [cache_hit]` p50 **`350 ms`** / p95 **`1,200 ms`** (`401` reqs, `0` fails); `/api/v1/query [compare_miss]` p50 **`530 ms`** / p95 **`1,500 ms`**; Cold `/api/v1/query [cache_miss]` p50 **`1,300 ms`** / p95 **`1,768 ms`** (`0` fails); `/api/v1/graph` p50 **`190–200 ms`** / p95 **`400–460 ms`** (`0` fails); `/api/v1/query [blocked_rail]` p50 **`23–30 ms`** (`0` fails).
