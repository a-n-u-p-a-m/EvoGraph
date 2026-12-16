# ruff: noqa: E501
"""Tier 2A: Public Multi-Hop Benchmark Evaluation (HotpotQA, 2WikiMultiHopQA, MuSiQue).

Evaluates EvoGraph's Bridge-Aware GraphRAG head-to-head against:
  1. `vector_only` (BGE-small-en-v1.5 dense cosine)
  2. `bm25_dense_rrf` (Okapi BM25 + BGE dense RRF)
  3. `lightrag_dual` (Low-level entity+1-hop + High-level community summary RRF)
  4. `hipporag_ppr` (Uniform-weight Personalized PageRank over KG, no bridge weight/stitching)
  5. `evograph_bridge_aware` (RRF + Tarjan articulation boost + bridge-weighted PPR + path stitching)

Protocol (Zero Gold Leakage):
  - Pools ALL unique Wikipedia paragraphs from 200 dev questions per dataset (~1,500-2,600 nodes!).
  - Builds the entity-mention graph purely by matching article titles in passage text (no gold labels).
  - Runs `TarjanStructuralEngine` + label-propagation communities to tag structural bridges & hubs.
  - Enforces STRICTLY EQUAL passage budgets B in {5, 10} for every retriever.
  - Reports Supporting-Doc Recall@B, All-Support Hit@B, Precision@B with 5,000-resample Paired
    Bootstrap + Holm-Bonferroni correction, plus End-to-End Answer EM & Token F1 via local Ollama LLM.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import string
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

import httpx
import torch
from datasets import load_dataset
from scripts.run_tier1_stats_and_abstention import holm_bonferroni, paired_bootstrap_test
from transformers import AutoModel, AutoTokenizer

from evograph.graph.ontology import Domain, EntityType, EvolutionaryEdge, GraphNode, RelationType
from evograph.graph.tarjan import TarjanStructuralEngine
from evograph.ingestion.embeddings import reciprocal_rank_fusion
from evograph.retrieval.communities import compute_local_ppr_acl, detect_research_communities

_TOK_RE = re.compile(r"[a-z0-9]{2,}")


def _norm_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _em_and_f1(pred: str, gold: str) -> tuple[float, float]:
    p = _norm_answer(pred)
    g = _norm_answer(gold)
    em = 1.0 if (p == g or (g and g in p and len(p.split()) <= len(g.split()) + 4)) else 0.0
    p_toks = p.split()
    g_toks = g.split()
    if not p_toks or not g_toks:
        return em, float(p_toks == g_toks)
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return em, 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return em, 2 * prec * rec / (prec + rec)


class BatchedBGEEmbedder:
    """Fast GPU-batched BAAI/bge-small-en-v1.5 embedder (L2-normalized tensors)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_name, local_files_only=True).to(self.device)
        self.model.eval()

    def encode(self, texts: list[str], batch_size: int = 128) -> torch.Tensor:
        vecs: list[torch.Tensor] = []
        for i in range(0, len(texts), batch_size):
            batch = [t[:600] for t in texts[i : i + batch_size]]
            enc = self.tok(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self.model(**enc).last_hidden_state[:, 0]
                out = torch.nn.functional.normalize(out, p=2, dim=-1)
            vecs.append(out.cpu())
        return torch.cat(vecs, dim=0)


def _load_benchmark_samples(name: str, n_questions: int = 200) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Load standardized (questions, title->passage_text) from HF public multi-hop datasets."""
    questions: list[dict[str, Any]] = []
    corpus: dict[str, str] = {}

    if name == "hotpotqa":
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
        idxs = list(range(len(ds)))
        random.Random(42).shuffle(idxs)
        for idx in idxs:
            if len(questions) >= n_questions:
                break
            ex = ds[idx]
            titles = ex["context"]["title"]
            sents_list = ex["context"]["sentences"]
            for t, sents in zip(titles, sents_list, strict=True):
                corpus.setdefault(t, " ".join(sents))
            gold_titles = sorted(set(ex["supporting_facts"]["title"]))
            if len(gold_titles) >= 2 and all(g in corpus for g in gold_titles):
                questions.append(
                    {
                        "qid": ex["id"],
                        "question": ex["question"],
                        "answer": ex["answer"],
                        "qtype": ex["type"],
                        "gold_titles": gold_titles,
                    }
                )

    elif name == "2wikimultihopqa":
        ds = load_dataset("framolfese/2WikiMultihopQA", split="validation")
        idxs = list(range(len(ds)))
        random.Random(42).shuffle(idxs)
        for idx in idxs:
            if len(questions) >= n_questions:
                break
            ex = ds[idx]
            titles = ex["context"]["title"]
            sents_list = ex["context"]["sentences"]
            for t, sents in zip(titles, sents_list, strict=True):
                corpus.setdefault(t, " ".join(sents))
            gold_titles = sorted(set(ex["supporting_facts"]["title"]))
            if len(gold_titles) >= 2 and all(g in corpus for g in gold_titles):
                questions.append(
                    {
                        "qid": ex["id"],
                        "question": ex["question"],
                        "answer": ex["answer"],
                        "qtype": ex.get("type", "multihop"),
                        "gold_titles": gold_titles,
                    }
                )

    elif name == "musique":
        ds = load_dataset("dgslibisey/MuSiQue", split="validation")
        idxs = list(range(len(ds)))
        random.Random(42).shuffle(idxs)
        for idx in idxs:
            if len(questions) >= n_questions:
                break
            ex = ds[idx]
            if not ex.get("answerable", True):
                continue
            gold_titles_set: set[str] = set()
            for para in ex["paragraphs"]:
                t = para["title"]
                corpus.setdefault(t, para["paragraph_text"])
                if para.get("is_supporting"):
                    gold_titles_set.add(t)
            gold_titles = sorted(gold_titles_set)
            if len(gold_titles) >= 2:
                questions.append(
                    {
                        "qid": ex["id"],
                        "question": ex["question"],
                        "answer": ex["answer"],
                        "qtype": f"{len(gold_titles)}hop",
                        "gold_titles": gold_titles,
                    }
                )
    else:
        raise ValueError(name)

    return questions, corpus


def _build_wiki_entity_graph(
    corpus: dict[str, str],
) -> tuple[list[str], dict[str, int], list[EvolutionaryEdge], set[str], set[str], list[list[str]]]:
    """Zero-leakage Wikipedia entity-mention graph + Tarjan bridges/articulations + communities."""
    titles = sorted(corpus.keys())
    title_to_idx = {t: i for i, t in enumerate(titles)}

    # Build fast inverted index of rare title anchor tokens to find exact title mentions in O(|V|*avg_len)
    # Only match titles >= 4 chars to avoid spurious short-word edges
    norm_titles: list[tuple[str, str, str]] = []  # (title, lower_title, anchor_token)
    token_to_titles: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for t in titles:
        tl = t.lower().strip()
        # Strip parenthetical disambiguation e.g. "Mercury (planet)" -> "mercury"
        base = re.sub(r"\s*\([^)]*\)$", "", tl).strip()
        if len(base) < 4:
            continue
        toks = _TOK_RE.findall(base)
        if not toks:
            continue
        # Use longest token as anchor filter for speed
        anchor = max(toks, key=len)
        token_to_titles[anchor].append((t, base))
        norm_titles.append((t, base, anchor))

    edge_pairs: set[tuple[str, str]] = set()
    for src in titles:
        text_low = corpus[src].lower()
        text_toks = set(_TOK_RE.findall(text_low))
        candidates: list[tuple[str, str]] = []
        for tok in text_toks:
            if tok in token_to_titles:
                candidates.extend(token_to_titles[tok])
        for dst, dst_base in candidates:
            if dst == src:
                continue
            if dst_base in text_low and re.search(rf"\b{re.escape(dst_base)}\b", text_low):
                pair = (src, dst) if src < dst else (dst, src)
                edge_pairs.add(pair)

    nodes = [
        GraphNode(
            id=t,
            name=t,
            entity_type=EntityType.CONCEPT,
            domain=Domain.GRAPH_ML,
            description=corpus[t][:200],
        )
        for t in titles
    ]
    edges = [
        EvolutionaryEdge(
            source_id=u,
            target_id=v,
            relation_type=RelationType.BRIDGES_TO,
            evidence="wiki_entity_mention",
        )
        for u, v in sorted(edge_pairs)
    ]

    # Run Tarjan structural analysis + community detection
    tarjan_res = TarjanStructuralEngine().analyze(nodes, edges)
    comms = detect_research_communities(nodes, edges, max_iters=10)
    node_comm: dict[str, int] = {}
    comm_groups: list[list[str]] = []
    for c in comms:
        comm_groups.append(c.member_ids)
        for mid in c.member_ids:
            node_comm[mid] = c.community_id

    for e in edges:
        if e.id in tarjan_res.bridge_edge_ids:
            e.is_bridge = True
        if node_comm.get(e.source_id, -1) != node_comm.get(e.target_id, -2):
            e.is_cross_domain = True

    return titles, title_to_idx, edges, tarjan_res.bridge_edge_ids, tarjan_res.articulation_node_ids, comm_groups


def _shortest_path_nodes(
    src: str, dst: str, adj: dict[str, list[str]], max_depth: int = 3
) -> list[str]:
    if src == dst:
        return [src]
    visited = {src}
    q: deque[tuple[str, list[str]]] = deque([(src, [src])])
    while q:
        curr, path = q.popleft()
        if len(path) - 1 >= max_depth:
            continue
        for nxt in adj.get(curr, ()):
            if nxt == dst:
                return [*path, nxt]
            if nxt not in visited:
                visited.add(nxt)
                q.append((nxt, [*path, nxt]))
    return []


def _synthesize_short_answer(
    client: httpx.Client,
    question: str,
    context_passages: list[tuple[str, str]],
    model: str = "qwen2.5:3b",
) -> str:
    ctx = "\n\n".join(f"[{t}]: {txt[:420]}" for t, txt in context_passages)
    prompt = (
        f"Context:\n{ctx}\n\n"
        f"Question: {question}\n"
        "Answer the question concisely in as few words as possible (just the exact entity name, "
        "date, yes/no, or short phrase) based strictly on the context above."
    )
    try:
        r = client.post(
            "http://127.0.0.1:11434/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 32,
            },
            timeout=30.0,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        return ""


def evaluate_dataset(
    name: str,
    bge: BatchedBGEEmbedder,
    http_client: httpx.Client,
    ollama_ok: bool,
    *,
    n_questions: int = 200,
    qa_sample: int = 40,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n=== [{name.upper()}] Loading {n_questions} dev questions & pooling Wikipedia corpus ===", flush=True)
    questions, corpus = _load_benchmark_samples(name, n_questions=n_questions)
    titles, title_to_idx, edges, bridges, articulations, comm_groups = _build_wiki_entity_graph(corpus)
    print(
        f"  Pooled corpus: |V|={len(titles)} Wikipedia articles, |E|={len(edges)} mention edges, "
        f"bridges={len(bridges)}, articulations={len(articulations)}, communities={len(comm_groups)}",
        flush=True,
    )

    # Batched GPU embeddings for all pooled Wikipedia articles + questions
    doc_texts = [f"{t}. {corpus[t]}" for t in titles]
    doc_vecs = bge.encode(doc_texts)  # [N, 384]
    q_vecs = bge.encode([q["question"] for q in questions])  # [Q, 384]
    sim_matrix = (q_vecs @ doc_vecs.T).numpy()  # [Q, N]

    # Precompute BM25 index over pooled corpus
    n_docs = len(titles)
    doc_tfs: list[Counter[str]] = []
    doc_lens: list[int] = []
    df: Counter[str] = Counter()
    inv_index: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for i, t in enumerate(titles):
        toks = _TOK_RE.findall(f"{t} {corpus[t]}".lower())
        tf = Counter(toks)
        doc_tfs.append(tf)
        doc_lens.append(len(toks))
        for tok, cnt in tf.items():
            df[tok] += 1
            inv_index[tok].append((i, cnt))
    avgdl = sum(doc_lens) / max(n_docs, 1)

    def _bm25_top(query: str, top_n: int = 60) -> list[str]:
        scores: dict[int, float] = defaultdict(float)
        for qt in set(_TOK_RE.findall(query.lower())):
            postings = inv_index.get(qt)
            if not postings:
                continue
            idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
            for doc_idx, f in postings:
                denom = f + 1.5 * (0.25 + 0.75 * doc_lens[doc_idx] / max(avgdl, 1e-6))
                scores[doc_idx] += idf * (f * 2.5) / max(denom, 1e-9)
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
        return [titles[i] for i, _ in ranked]

    # Precompute uniform adj (HippoRAG), bridge-weighted adj (EvoGraph), unweighted adj (stitching)
    adj_uniform: dict[str, list[tuple[str, float]]] = {t: [] for t in titles}
    adj_bridge: dict[str, list[tuple[str, float]]] = {t: [] for t in titles}
    adj_plain: dict[str, list[str]] = {t: [] for t in titles}
    for e in edges:
        adj_uniform[e.source_id].append((e.target_id, 1.0))
        adj_uniform[e.target_id].append((e.source_id, 1.0))
        bw = 1.6 if (e.is_bridge or e.is_cross_domain) else 1.0
        adj_bridge[e.source_id].append((e.target_id, bw))
        adj_bridge[e.target_id].append((e.source_id, bw))
        adj_plain[e.source_id].append(e.target_id)
        adj_plain[e.target_id].append(e.source_id)

    # Precompute community summary vectors for LightRAG-style dual baseline
    comm_texts = [
        " ".join(f"{m}: {corpus[m][:90]}" for m in grp[:5]) for grp in comm_groups
    ]
    comm_vecs = bge.encode(comm_texts) if comm_texts else torch.zeros((0, 384))
    q_comm_sims = (q_vecs @ comm_vecs.T).numpy() if len(comm_texts) > 0 else None

    # Retrieve ranked top-10 candidate list for all 5 methods on all 200 questions
    methods = ("vector_only", "bm25_dense_rrf", "lightrag_dual", "hipporag_ppr", "evograph_bridge_aware")
    retrieved_lists: dict[str, list[list[str]]] = {m: [] for m in methods}

    for qi, q in enumerate(questions):
        sims = sim_matrix[qi]
        # Top-60 dense candidates
        top_vec_idx = sims.argsort()[::-1][:60]
        vec_ranked = [titles[i] for i in top_vec_idx]
        bm25_ranked = _bm25_top(q["question"], top_n=60)
        rrf_scores = reciprocal_rank_fusion([vec_ranked, bm25_ranked], k=30)
        rrf_ranked = sorted(rrf_scores.keys(), key=lambda t: rrf_scores[t], reverse=True)

        # 1. vector_only
        retrieved_lists["vector_only"].append(vec_ranked[:10])
        # 2. bm25_dense_rrf
        retrieved_lists["bm25_dense_rrf"].append(rrf_ranked[:10])

        # 3. lightrag_dual (low-level entity+1-hop + high-level community summaries via RRF)
        low_cand: dict[str, float] = {t: rrf_scores.get(t, 0.0) for t in rrf_ranked[:20]}
        for s in rrf_ranked[:3]:
            for nbr in adj_plain.get(s, ())[:8]:
                low_cand[nbr] = max(low_cand.get(nbr, 0.0), 0.75 * rrf_scores.get(s, 0.0))
        low_rank = sorted(low_cand.keys(), key=lambda t: low_cand[t], reverse=True)[:30]
        high_rank: list[str] = []
        if q_comm_sims is not None:
            top_c = q_comm_sims[qi].argsort()[::-1][:5]
            for ci in top_c:
                for m in comm_groups[int(ci)]:
                    if m not in high_rank:
                        high_rank.append(m)
                    if len(high_rank) >= 30:
                        break
        lr_fused = reciprocal_rank_fusion([low_rank, high_rank], k=30)
        retrieved_lists["lightrag_dual"].append(
            sorted(lr_fused.keys(), key=lambda t: lr_fused[t], reverse=True)[:10]
        )

        # 4. hipporag_ppr (Uniform-weight ACL PPR from RRF seeds, NO bridge weight/stitching/articulation)
        hippo_seeds = rrf_ranked[:4]
        ppr_u = compute_local_ppr_acl(hippo_seeds, adj_uniform, alpha=0.20, epsilon=1e-4)
        hippo_score: dict[str, float] = {}
        for cand in set(ppr_u.keys()) | set(rrf_ranked[:20]):
            hippo_score[cand] = ppr_u.get(cand, 0.0) + 0.5 * rrf_scores.get(cand, 0.0)
        retrieved_lists["hipporag_ppr"].append(
            sorted(hippo_score.keys(), key=lambda t: hippo_score[t], reverse=True)[:10]
        )

        # 5. evograph_bridge_aware (Articulation-boosted seeds + Bridge-weighted ACL PPR + Shortest-path stitching)
        evo_seeds = sorted(
            rrf_ranked[:20],
            key=lambda t: rrf_scores.get(t, 0.0) * (1.15 if t in articulations else 1.0),
            reverse=True,
        )[:4]
        ppr_b = compute_local_ppr_acl(evo_seeds, adj_bridge, alpha=0.20, epsilon=1e-4)
        stitched_bonus: dict[str, float] = {}
        for i in range(len(evo_seeds)):
            for j in range(i + 1, len(evo_seeds)):
                path = _shortest_path_nodes(evo_seeds[i], evo_seeds[j], adj_plain, max_depth=3)
                for pnode in path:
                    stitched_bonus[pnode] = stitched_bonus.get(pnode, 0.0) + 0.08
        evo_score: dict[str, float] = {}
        for cand in set(ppr_b.keys()) | set(stitched_bonus.keys()) | set(rrf_ranked[:20]):
            evo_score[cand] = (
                ppr_b.get(cand, 0.0)
                + 0.5 * rrf_scores.get(cand, 0.0)
                + stitched_bonus.get(cand, 0.0)
                + (0.02 if cand in articulations and cand in ppr_b else 0.0)
            )
        retrieved_lists["evograph_bridge_aware"].append(
            sorted(evo_score.keys(), key=lambda t: evo_score[t], reverse=True)[:10]
        )

    # Score Supporting-Doc Recall@B, All-Support Exact Hit@B, Precision@B for B in {5, 10}
    budget_results: dict[str, Any] = {}
    paired_tests: list[dict[str, Any]] = []
    for budget in (5, 10):
        bkey = f"B={budget}"
        per_m: dict[str, dict[str, list[float]]] = {}
        for m in methods:
            recs, hits, precs = [], [], []
            for qi, q in enumerate(questions):
                picked = set(retrieved_lists[m][qi][:budget])
                gold = set(q["gold_titles"])
                r = len(picked & gold) / max(len(gold), 1)
                recs.append(r)
                hits.append(1.0 if gold.issubset(picked) else 0.0)
                precs.append(len(picked & gold) / max(len(picked), 1))
            per_m[m] = {"recall": recs, "all_support_hit": hits, "precision": precs}

        summary_rows = []
        for m in methods:
            row = {
                "method": m,
                "support_recall": round(sum(per_m[m]["recall"]) / len(questions), 4),
                "all_support_hit": round(sum(per_m[m]["all_support_hit"]) / len(questions), 4),
                "precision": round(sum(per_m[m]["precision"]) / len(questions), 4),
            }
            summary_rows.append(row)
            print(
                f"  [{name:15s}] {bkey:4s} | {m:22s} | SupRec={row['support_recall']:.4f} "
                f"| AllHit={row['all_support_hit']:.4f} | Prec={row['precision']:.4f}",
                flush=True,
            )
        budget_results[bkey] = summary_rows

        # Paired bootstrap: EvoGraph vs HippoRAG-PPR AND EvoGraph vs strongest non-EvoGraph baseline
        baselines_only = [m for m in methods if m != "evograph_bridge_aware"]
        best_bl = max(baselines_only, key=lambda m: sum(per_m[m]["recall"]) / len(questions))
        for target_m in sorted({best_bl, "hipporag_ppr", "bm25_dense_rrf"}):
            pb_rec = paired_bootstrap_test(
                per_m["evograph_bridge_aware"]["recall"], per_m[target_m]["recall"], n_boot=5000, seed=42 + budget
            )
            pb_hit = paired_bootstrap_test(
                per_m["evograph_bridge_aware"]["all_support_hit"],
                per_m[target_m]["all_support_hit"],
                n_boot=5000,
                seed=99 + budget,
            )
            paired_tests.append(
                {
                    "budget": bkey,
                    "metric": "support_recall",
                    "vs": target_m,
                    **pb_rec,
                }
            )
            paired_tests.append(
                {
                    "budget": bkey,
                    "metric": "all_support_hit",
                    "vs": target_m,
                    **pb_hit,
                }
            )

    # Apply Holm-Bonferroni within dataset
    p_holms = holm_bonferroni([t["p_raw"] for t in paired_tests])
    for t, ph in zip(paired_tests, p_holms, strict=True):
        t["p_holm"] = ph
        t["significant_0_05"] = ph < 0.05

    # End-to-End QA (EM & F1) on qa_sample questions at B=5 using local Ollama LLM
    e2e_qa: dict[str, Any] = {}
    if ollama_ok:
        print(f"  Running End-to-End QA EM/F1 on {qa_sample} {name} questions (B=5)...", flush=True)
        for m in ("vector_only", "bm25_dense_rrf", "hipporag_ppr", "evograph_bridge_aware"):
            ems, f1s = [], []
            for qi in range(min(qa_sample, len(questions))):
                q = questions[qi]
                passages = [(t, corpus[t]) for t in retrieved_lists[m][qi][:5]]
                ans = _synthesize_short_answer(http_client, q["question"], passages)
                em, f1 = _em_and_f1(ans, q["answer"])
                ems.append(em)
                f1s.append(f1)
            e2e_qa[m] = {
                "qa_count": len(ems),
                "exact_match": round(sum(ems) / max(len(ems), 1), 4),
                "token_f1": round(sum(f1s) / max(len(f1s), 1), 4),
            }
            print(
                f"    QA [{m:22s}] EM={e2e_qa[m]['exact_match']:.4f} | F1={e2e_qa[m]['token_f1']:.4f}",
                flush=True,
            )

    return {
        "dataset": name,
        "num_questions": len(questions),
        "pooled_corpus_nodes": len(titles),
        "entity_mention_edges": len(edges),
        "tarjan_bridges": len(bridges),
        "tarjan_articulations": len(articulations),
        "communities": len(comm_groups),
        "equal_budget_results": budget_results,
        "paired_bootstrap_holm": paired_tests,
        "end_to_end_qa_B5": e2e_qa,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    for pvar in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ.pop(pvar, None)

    bge = BatchedBGEEmbedder("BAAI/bge-small-en-v1.5")
    with httpx.Client(trust_env=False) as http_client:
        try:
            ollama_ok = http_client.get("http://127.0.0.1:11434/api/tags", timeout=3.0).status_code == 200
        except Exception:
            ollama_ok = False
        print(f"Batched BGE device={bge.device} | Ollama QA available={ollama_ok}", flush=True)

        results: dict[str, Any] = {}
        for ds_name in ("hotpotqa", "2wikimultihopqa", "musique"):
            results[ds_name] = evaluate_dataset(
                ds_name, bge, http_client, ollama_ok, n_questions=200, qa_sample=40
            )

    out_path = Path("data/experiments/tier2_public_benchmarks_exact.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved all 3 public multi-hop benchmarks -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
