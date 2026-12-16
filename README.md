# EvoGraph

**A Dual-Level GraphRAG, Custom GPU Kernel, RLVR Alignment, & Production Serving Platform** for tracing interdisciplinary ML research lineages across **Mechanistic Interpretability**, **GraphML**, and **Causal AI**.

> **Technical Write-Up:** [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) (workshop-paper format: method, ablations, error taxonomy, negative results, limitations) · **Consolidated Results (Single Source of Truth):** [EXPERIMENTS_REPORT.md](EXPERIMENTS_REPORT.md) · **Committed Raw Artifacts:** [data/experiments/](data/experiments/) · **Build Log:** [EXPLANATION.md](EXPLANATION.md)

---

## Headline Empirical Results (Zero Simulations — Single RTX 4050 6 GB + Live Docker)

All retrieval comparisons enforce **strictly equal node/passage budgets** with **5,000-resample paired bootstrap** (and paper-level cluster bootstrap for RLVR) + Holm–Bonferroni correction. Every number below maps directly to a committed JSON artifact in `data/experiments/`.

| Evaluation Axis | Headline Measurement | Strongest Baseline / Comparison | Key Caveat / Finding |
|---|---|---|---|
| **Query-Type Regime Router on 300-Paper OpenAlex Graph** (`445` nodes, `2,258` edges, `B=8`, dev-frozen $\tau^*=0.80$) | **Held-Out Test (`n=196`):** **`0.709` 3-suite macro Recall@8** (`0.857` two-endpoint, `0.662` single-endpoint citations, `0.607` title-free abstract synthesis); Full (`n=280`): **`0.719`** | Beats every static baseline on held-out test: **`+11.9 pp`** vs `evograph_full`, **`+15.4 pp`** vs `lightrag_dual`, **`+19.3 pp`** vs `hipporag_ppr`, **`+29.4 pp`** vs `bm25_dense_rrf` (`p_holm < 0.01`) | Classifies queries purely from distinct confident seeds (`>=2` stitch, `1` 1-hop, `0` non-pendant PPR); resolves static stitching's `-5.0 pp` title-free regression |
| **Public Multi-Hop Benchmarks** (Pooled distractor corpora: `6,360` passages from `200` dev Qs/dataset — *not* full Wikipedia) | **Frozen router ($\tau^*=0.80$, zero re-tuning):** **HotpotQA `B=5`:** `0.920` (`0.930` HippoRAG); **2Wiki `B=5 / B=10`:** `0.895` (`0.899` LightRAG) / **`0.986`**; **MuSiQue `B=5 / B=10`:** `0.545` / **`0.665`** | Beats BM25+Dense on all three and achieves top Recall@10 on 2Wiki & MuSiQue; entity co-mention repair cuts `missing_mention_edge` `40% → 36%` and lifts MuSiQue `B=10` (`0.686` at `df<=3`), but dilutes distractor-dense 2-hop `B=5` | `83–92%` of Wikipedia Tarjan bridges are degree-1 pendants; separate 50-failure audits: Internal `64%` truncation (`4%` missing edges) vs. Public `48%` truncation + `40%→36%` missing mention edges |
| **ACL Local Push PPR & Incremental Tarjan** (`10k–100k` nodes) | **ACL Local PPR (`100k` connected BA):** **`6.45 ms`** touching only **`0.51%`** (`506` nodes) of graph, **`4.42×` faster than vectorized `scipy.sparse` CSR** (`28.47 ms`, crossover `~50k`), `0.80–0.95` Top-20 overlap | Incremental Tarjan: `1,040×` at $|V_c|=50$ (`0.195 ms`), `60.5×` at `1,000`, `100%` parity — saturates at `0.81×` on a single `100k` giant component | ACL stays flat (`4.6–6.9 ms`) regardless of total graph size |
| **Triton 3.3.1 GPU Kernels** (`do_bench`, 5 interleaved repeats, locked `2370 MHz`, RTX 4050 `192 GB/s` peak) | **Fused RMSNorm + Residual:** FWD **`89.1%` peak** (`0.785 ms`, `171.1 GB/s`), **FWD+BWD `81.9%` peak (`1.921 ms`, `157.2 GB/s`)**; **SwiGLU:** `88.0%` FWD / `88.7%` FWD+BWD | **Beats `torch.compile` Inductor by `15.6%` (`1.156×`) on RMSNorm+Residual FWD+BWD** (`1.921` vs `2.220 ms`, `70.9%` peak) via 64-block persistent SRAM reduction (`128×` smaller HBM write) | `torch.testing.assert_close` parity; matches Inductor on FWD (`0.785` vs `0.789 ms`) |
| **RLVR Alignment** (`Qwen2.5-0.5B-Instruct`, `336/36/48` paper-disjoint split across `4` held-out test papers, unseen **`roberta-large-mnli`** + strict 1–5 `qwen2.5:7b`) | **QLoRA SFT** improved RoBERTa-NLI (`0.239 → 0.803`, `+52` to `+67 pp`), repetition, and EOS (`0% → 100%`) on **all 4/4 held-out papers**; **GRPO** reaches best operating point (`0.814` NLI, `95.8%` $\ge 4$, `0.0049` rep, `100%` EOS) | On-policy SFT-sampled **DPO $\beta$-sweep** ($\beta=0.5, \text{lr}=1\text{e-}5$) fixes earlier collapse (`0.793` NLI, `4.32` Judge, `97.9%` EOS) | Reported per paper across the 4 held-out papers rather than an underpowered 4-cluster p-value |
| **Controlled 4-Way Production Serving Ablation** (`15u × 60s` matched Locust, live Neo4j + Redis + Postgres) | **Decouple Only (3B):** Warm RPS `1.70 → 5.65` (`3.3×`), `cache_hit` p50 `370 ms`, miss p95 `32–43 s`; **+ CPU-Pinned vLLM 3B-AWQ:** Warm **`7.96 req/s`** (`4.7×`), `cache_hit` **`290 ms`** (`11.4×` vs unpinned), miss p95 **`9.7 s`** (`3.3×` vs B); **+ vLLM 0.5B:** `15.09 / 14.35 req/s`, miss p95 `1.5–1.8 s` | **Quality trade-off (40 live Qs, `0` fallbacks):** `3B-AWQ` achieves `30.0%` (`12/40`) vs `0.5B` `10.0%` (`4/40`) strict $\ge 4$ pass rate (**suggestive**, Fisher `p = 0.048` on `n = 40`) | CPU-core pinning (`vLLM --cpus=4`, pinned BGE + API) eliminates WSL2 cache-hit contention (`3,300 → 290 ms`); motivates Small-to-Large cascade routing |
| **Calibrated Abstention** (disjoint 50 cal / 50 test, exact `service.py` scorer) | **Test AURC `0.1534`** (matches oracle `0.1534`); `100.0%` coverage / `88.0%` abstention at frozen $\tau^*=0.32$ (`F1 = 0.936`) | Zero train/serve skew; identical scoring formula in production | — |

---

## System Architecture

```mermaid
flowchart LR
    U["Researcher / Next.js + Sigma.js UI"] --> GW["FastAPI Gateway (:8000)<br/>Rate Limit + Input Guardrail (DeBERTa-v3)"]
    GW --> EMB["Dedicated CPU BGE Sidecar (:11435)<br/>LRU Cache + Keep-Alive Pool"]
    GW --> RC["Redis 7.4 Semantic Cache<br/>Filter-Scoped + Directional Guard"]
    GW --> RET["Dual-Level GraphRAG Retriever<br/>RRF + ACL Local PPR + Non-Pendant Bridges"]
    RET --> N4J["Neo4j 5.24 (HNSW + Typed Lineages<br/>+ PDF Chunks + Quantitative Claims)"]
    GW --> VLLM["Docker vLLM (:8001)<br/>Qwen2.5-3B-AWQ / 0.5B + APC + PagedAttention"]
    VLLM --> GRD["Output Grounding Verifier<br/>DeBERTa-v3 NLI + Chunk Quarantine"]
    GW --> OBS["Prometheus + Grafana + OTel + Langfuse + MLflow"]
    PDF["arXiv PDF / OpenAlex"] --> ING["Redis Streams Cold Path<br/>PyMuPDF + PostgreSQL HITL + Incremental Tarjan"] --> N4J
```

---

## Negative Results & Falsified Hypotheses (Kept Candidly)

1. **Tarjan Bridge Weighting & Path Stitching Regime Limits:** `83.3–91.8%` of Tarjan bridges in pooled Wikipedia mention graphs (and `100%` of the `2` bridges in the dense 300-paper OpenAlex graph) are degree-1 dead-end pendants. Naive path stitching drives `+10.6 pp` when both endpoints are named in the query, but **hurts `-5.0 pp`** on title-free abstract synthesis (`0.633` vs `0.683`) and **`-2.0 pp`** on MuSiQue `B=5`. Filtering out degree-1 pendants and gating off stitching on noisy queries fixes both regressions.
2. **Parameter-Matched MoLE Ablation (5 seeds, `N=113`):** Matching parameter count (`50,688` params) showed dense LoRA `r=66` (`val_cos = 0.8872`, `84.5 ms`) and frozen uniform averaging (`0.8867`, `169.0 ms`) **outperform** learned Top-2 MoLE routing (`0.8635`, `12.6×` slower). Further MoLE investment was halted.
3. **Small-LLM PDF Triple Extraction:** `3B` extraction hit Entity F1 `0.267` / Typed Relation F1 `0.105` on 5 gold papers; upgrading to `qwen2.5:7b` + Method/Related Work + 3× self-consistency lifted Entity Precision (`0.300 → 0.385`) at lower recall (`15`-paper gold Entity F1 `0.236`). Structured citation/concept linking (OpenAlex) proved far more reliable at scale.
4. **Offline Synthetic-Negative DPO vs. On-Policy Tuned DPO:** Initial offline DPO collapsed (`0.236` NLI) due to out-of-distribution synthetic rejected strings + high `lr=5e-5`. Switching to on-policy SFT-sampled preference pairs + `lr=1e-5` + $\beta$ sweep completely fixed DPO (`0.793` RoBERTa-NLI, `97.9%` EOS); once fixed, post-SFT gains of GRPO over SFT and tuned DPO are modest and not statistically significant under paper-cluster resampling.
5. **Component-Local Tarjan on Single Giant Components:** On connected Barabási–Albert graphs (`|V_c| = N`), incremental Tarjan runs at `0.76–0.81×` vs. full recompute; speedups scale inversely with $|V_c|/|V|$ (`1,040×` at $|V_c|=50$ → `3.7×` at `15k`).

---

## Limitations

- **Single-GPU Hardware Scope:** Multi-rank PyTorch FSDP2 (`fully_shard` `DTensor`) and DCP `4 → 2` resharding (`7.45e-9` max weight diff) are verified over single-node multi-process `gloo` rather than multi-GPU `NCCL` scaling (paid cloud GPUs intentionally excluded). Serving runs on a single RTX 4050 GPU.
- **Prompt-Injection Precision/Recall Trade-off:** On public `deepset/prompt-injections` (`n=662`), `ProtectAI/deberta-v3-base-prompt-injection-v2` + regex achieves `96.4%` precision (`1.0%` FPR) at `40.7%` recall (`F1 = 0.572`); indirect PDF-chunk defense achieves `100%` precision (`0/50` FP) at `22%` recall. Defense-in-depth relies on deterministic read-only `CypherASTValidator` + `OutputGroundingVerifier`.
- **Human Judge Agreement ($\kappa$):** `data/experiments/human_eval_labeling_sheet.csv` exports 100 `(question, reference, candidate, qwen2.5:7b judge)` rows and `scripts/compute_cohens_kappa.py` computes Cohen's $\kappa$ once human annotations are entered; no human labels are simulated.

---

## Quick Start & One-Command Reproduction

```bash
# 1. Verify full test, lint, and typecheck gates (Python + Vitest)
make lint
make typecheck
make test

# 2. Reproduce CPU-fast Tier 1 statistics, Tarjan, ACL vs scipy PPR, and calibrated abstention
make reproduce-fast

# 3. Reproduce full RTX 4050 GPU + public multi-hop + OpenAlex + RLVR + 3B serving suite
make reproduce-full

# 4. Launch full 10-container Docker stack (Neo4j, Redis, Postgres, API, Web, MLflow, Langfuse, Grafana)
make up
```
