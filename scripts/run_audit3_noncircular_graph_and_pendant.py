# ruff: noqa: B023, E402, E501
"""Audit 3 Items 1 & 2: Non-Circular 300-Paper Graph Eval, Component Ablation,
Degree-1 Pendant Bridge Hypothesis Test, and Separate Public-Benchmark 50-Failure Audit.

Addresses two core scientific critiques directly:
1. Tests whether EvoGraph's gains on the 300-paper OpenAlex graph survive when:
   (a) path stitching, bridge weighting, and articulation boosting are ablated one-by-one;
   (b) questions are NON-CIRCULAR:
       - Single-endpoint OpenAlex reference-chain questions (names ONLY the citing paper;
         gold = unseen referenced ancestor papers in the corpus, never named in the prompt).
       - LLM-written abstract synthesis questions (generated from abstracts with strict
         title-leakage filtering so neither paper title appears in the question).
2. Directly tests the degree-1 pendant bridge hypothesis across HotpotQA, 2WikiMultiHopQA,
   and MuSiQue (pooled distractor corpora, n=200 each, 6,360 pooled passages):
   - Measures the exact fraction of Tarjan bridges that are degree-1 dead-end pendants
     (min(deg(u), deg(v)) == 1) vs. true non-pendant inter-cluster bridges (min >= 2).
   - Evaluates `evograph_non_pendant_bridges` (weighting ONLY non-pendant bridges) against
     `evograph_all_bridges`, `hipporag_ppr`, and `bm25_dense_rrf` at B=5 and B=10.
3. Runs a dedicated 50-failure error taxonomy on the PUBLIC multi-hop benchmarks
   (MuSiQue + HotpotQA), separate from the internal corpus failure audit.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx
import torch
from scripts.run_tier1_stats_and_abstention import holm_bonferroni, paired_bootstrap_test
from scripts.run_tier2_public_benchmarks import (
    BatchedBGEEmbedder,
    _build_wiki_entity_graph,
    _load_benchmark_samples,
    _shortest_path_nodes,
)
from scripts.run_tier3_auto_graph import _reconstruct_abstract

from evograph.graph.ontology import Domain, EntityType, EvolutionaryEdge, GraphNode, RelationType
from evograph.graph.tarjan import TarjanStructuralEngine
from evograph.ingestion.embeddings import reciprocal_rank_fusion
from evograph.retrieval.communities import compute_local_ppr_acl, detect_research_communities

_TOK_RE = re.compile(r"[a-z0-9]{2,}")


def _fetch_or_load_300_papers(cache_path: Path) -> list[dict[str, Any]]:
    if cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(data) >= 250:
            print(f"  Loaded {len(data)} cached OpenAlex papers from {cache_path}", flush=True)
            return data

    queries = [
        (Domain.MECHANISTIC_INTERPRETABILITY.value, "mechanistic interpretability circuits sparse autoencoders transformers"),
        (Domain.GRAPH_ML.value, "graph neural networks explainability invariant graph learning"),
        (Domain.CAUSAL_AI.value, "causal representation learning invariant risk minimization structural causal models"),
    ]
    papers: dict[str, dict[str, Any]] = {}
    with httpx.Client(trust_env=False) as client:
        for dom_val, qstr in queries:
            for page in (1, 2):
                r = client.get(
                    "https://api.openalex.org/works",
                    params={
                        "search": qstr,
                        "per-page": 55,
                        "page": page,
                        "select": "id,title,publication_year,cited_by_count,abstract_inverted_index,referenced_works,concepts",
                    },
                    headers={"User-Agent": "EvoGraphResearchBot/1.0 (mailto:research@evograph.local)"},
                    timeout=25.0,
                )
                r.raise_for_status()
                for w in r.json().get("results", []):
                    wid = w.get("id", "")
                    title = (w.get("title") or "").strip()
                    abs_txt = _reconstruct_abstract(w.get("abstract_inverted_index"))
                    if not wid or not title or len(abs_txt) < 60:
                        continue
                    if wid not in papers and sum(1 for p in papers.values() if p["domain"] == dom_val) < 100:
                        papers[wid] = {
                            "id": wid.rsplit("/", 1)[-1],
                            "openalex_id": wid,
                            "title": title,
                            "year": w.get("publication_year") or 2023,
                            "cited_by_count": w.get("cited_by_count") or 0,
                            "abstract": abs_txt,
                            "domain": dom_val,
                            "referenced_works": [rw.rsplit("/", 1)[-1] for rw in (w.get("referenced_works") or [])],
                            "concepts": [
                                c["display_name"]
                                for c in (w.get("concepts") or [])
                                if float(c.get("score", 0.0)) >= 0.35 and int(c.get("level", 0)) >= 2
                            ][:6],
                        }
    paper_list = list(papers.values())
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(paper_list, indent=2), encoding="utf-8")
    print(f"  Fetched & cached {len(paper_list)} OpenAlex papers -> {cache_path}", flush=True)
    return paper_list


def _bridge_topology_stats(
    edges: list[EvolutionaryEdge],
    bridge_edge_ids: set[str],
) -> dict[str, Any]:
    deg: Counter[str] = Counter()
    for e in edges:
        deg[e.source_id] += 1
        deg[e.target_id] += 1

    total_bridges = 0
    pendant_bridges = 0
    non_pendant_bridges = 0
    non_pendant_ids: set[str] = set()
    for e in edges:
        if e.id in bridge_edge_ids:
            total_bridges += 1
            if min(deg[e.source_id], deg[e.target_id]) <= 1:
                pendant_bridges += 1
            else:
                non_pendant_bridges += 1
                non_pendant_ids.add(e.id)
    return {
        "total_edges": len(edges),
        "total_tarjan_bridges": total_bridges,
        "pendant_bridges_deg1": pendant_bridges,
        "pendant_bridge_fraction": round(pendant_bridges / max(total_bridges, 1), 4),
        "non_pendant_bridges_deg2plus": non_pendant_bridges,
        "non_pendant_bridge_fraction": round(non_pendant_bridges / max(total_bridges, 1), 4),
        "non_pendant_ids": non_pendant_ids,
    }


def _generate_llm_abstract_questions(
    paper_pairs: list[tuple[dict[str, Any], dict[str, Any], str]],
    target_n: int = 60,
) -> list[dict[str, Any]]:
    """Generate non-circular synthesis questions from paper abstracts without mentioning titles."""
    questions: list[dict[str, Any]] = []
    with httpx.Client(trust_env=False) as client:
        for p1, p2, link_kind in paper_pairs:
            if len(questions) >= target_n:
                break
            prompt = (
                "Write ONE concise technical research question (18-32 words) that requires synthesizing "
                "the methods or findings of BOTH scientific abstracts below.\n"
                "CRITICAL RULES:\n"
                "1. Do NOT mention either paper's title or authors.\n"
                "2. Focus on the underlying techniques, mathematical concepts, or limitations.\n"
                "3. Output ONLY the single question ending with '?'.\n\n"
                f"Abstract A: {p1['abstract'][:420]}\n\n"
                f"Abstract B: {p2['abstract'][:420]}\n\n"
                "Question:"
            )
            try:
                resp = client.post(
                    "http://127.0.0.1:11434/api/chat",
                    json={
                        "model": "qwen2.5:3b",
                        "messages": [{"role": "user", "content": prompt}],
                        "stream": False,
                        "options": {"temperature": 0.2, "num_predict": 80},
                    },
                    timeout=45.0,
                )
                resp.raise_for_status()
                q_txt = resp.json()["message"]["content"].strip().strip('"').split("\n")[0].strip()
            except Exception:
                continue

            if not q_txt.endswith("?") or len(q_txt.split()) < 10:
                continue

            # Strict title-leakage check: reject if >= 4 consecutive title words appear in question
            q_low = " ".join(_TOK_RE.findall(q_txt.lower()))
            leaked = False
            for title in (p1["title"], p2["title"]):
                t_toks = _TOK_RE.findall(title.lower())
                if len(t_toks) >= 4:
                    for i in range(len(t_toks) - 3):
                        ngram = " ".join(t_toks[i : i + 4])
                        if ngram in q_low:
                            leaked = True
                            break
                if leaked:
                    break
            if leaked:
                continue

            questions.append(
                {
                    "question": q_txt,
                    "expected_ids": [p1["id"], p2["id"]],
                    "link_kind": link_kind,
                    "cross_domain": p1["domain"] != p2["domain"],
                }
            )
    return questions


def run_part_a_300paper_ablation_and_noncircular(embedder: BatchedBGEEmbedder) -> dict[str, Any]:
    print("\n=== [Audit 3 / Part A] 300-Paper OpenAlex Graph: Ablation & Non-Circular Evaluation ===", flush=True)
    paper_list = _fetch_or_load_300_papers(Path("data/experiments/openalex_300paper_cache.json"))
    paper_by_id = {p["id"]: p for p in paper_list}
    paper_id_set = set(paper_by_id.keys())

    concept_counts: Counter[str] = Counter()
    for p in paper_list:
        for c in p["concepts"]:
            concept_counts[c] += 1
    kept_concepts = {c for c, cnt in concept_counts.items() if cnt >= 2}

    nodes: dict[str, GraphNode] = {}
    for p in paper_list:
        nodes[p["id"]] = GraphNode(
            id=p["id"],
            name=p["title"],
            entity_type=EntityType.PAPER,
            domain=Domain(p["domain"]),
            description=p["abstract"],
            year=int(p["year"]),
            source_papers=[p["openalex_id"]],
        )

    concept_domains: dict[str, Counter[str]] = defaultdict(Counter)
    for p in paper_list:
        for c in p["concepts"]:
            if c in kept_concepts:
                concept_domains[c][p["domain"]] += 1

    for c in sorted(kept_concepts):
        cid = "concept_" + re.sub(r"[^a-z0-9]+", "_", c.lower()).strip("_")
        dom = Domain(concept_domains[c].most_common(1)[0][0])
        nodes[cid] = GraphNode(
            id=cid,
            name=c,
            entity_type=EntityType.CONCEPT,
            domain=dom,
            description=f"OpenAlex scientific concept '{c}' bridging {len(concept_domains[c])} domains across {concept_counts[c]} indexed papers.",
        )

    edges: list[EvolutionaryEdge] = []
    seen_pairs: set[tuple[str, str]] = set()
    directed_citations: dict[str, list[str]] = defaultdict(list)

    for p in paper_list:
        for ref_id in p["referenced_works"]:
            if ref_id in paper_id_set and ref_id != p["id"]:
                directed_citations[p["id"]].append(ref_id)
                pair = (p["id"], ref_id) if p["id"] < ref_id else (ref_id, p["id"])
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    is_cross = nodes[p["id"]].domain != nodes[ref_id].domain
                    edges.append(
                        EvolutionaryEdge(
                            source_id=p["id"],
                            target_id=ref_id,
                            relation_type=RelationType.BRIDGES_TO if is_cross else RelationType.CITES,
                            evidence="OpenAlex referenced_works citation link",
                            is_cross_domain=is_cross,
                        )
                    )
        for c in p["concepts"]:
            if c in kept_concepts:
                cid = "concept_" + re.sub(r"[^a-z0-9]+", "_", c.lower()).strip("_")
                pair = (p["id"], cid) if p["id"] < cid else (cid, p["id"])
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    is_cross = nodes[p["id"]].domain != nodes[cid].domain
                    edges.append(
                        EvolutionaryEdge(
                            source_id=p["id"],
                            target_id=cid,
                            relation_type=RelationType.BRIDGES_TO if is_cross else RelationType.USES_METHOD,
                            evidence=f"OpenAlex automated concept link ({c})",
                            is_cross_domain=is_cross,
                        )
                    )

    node_list = list(nodes.values())
    tarjan_res = TarjanStructuralEngine().analyze(node_list, edges)
    bstats = _bridge_topology_stats(edges, tarjan_res.bridge_edge_ids)
    non_pendant_ids = bstats.pop("non_pendant_ids")
    for nd in node_list:
        nd.is_articulation = nd.id in tarjan_res.articulation_node_ids
    for e in edges:
        e.is_bridge = e.id in tarjan_res.bridge_edge_ids

    print(
        f"  300-Paper Graph Topology: |V|={len(node_list)}, |E|={len(edges)}, "
        f"Tarjan bridges={bstats['total_tarjan_bridges']} "
        f"(pendant deg-1={bstats['pendant_bridges_deg1']} [{bstats['pendant_bridge_fraction']*100:.1f}%], "
        f"non-pendant deg>=2={bstats['non_pendant_bridges_deg2plus']} [{bstats['non_pendant_bridge_fraction']*100:.1f}%])",
        flush=True,
    )

    adj_plain: dict[str, list[str]] = {n.id: [] for n in node_list}
    adj_uniform: dict[str, list[tuple[str, float]]] = {n.id: [] for n in node_list}
    adj_bridge_all: dict[str, list[tuple[str, float]]] = {n.id: [] for n in node_list}
    adj_bridge_nonpendant: dict[str, list[tuple[str, float]]] = {n.id: [] for n in node_list}
    for e in edges:
        adj_plain[e.source_id].append(e.target_id)
        adj_plain[e.target_id].append(e.source_id)
        adj_uniform[e.source_id].append((e.target_id, 1.0))
        adj_uniform[e.target_id].append((e.source_id, 1.0))
        w_all = 1.8 if (e.is_bridge or e.is_cross_domain) else 1.0
        w_np = 1.8 if (e.id in non_pendant_ids or e.is_cross_domain) else 1.0
        adj_bridge_all[e.source_id].append((e.target_id, w_all))
        adj_bridge_all[e.target_id].append((e.source_id, w_all))
        adj_bridge_nonpendant[e.source_id].append((e.target_id, w_np))
        adj_bridge_nonpendant[e.target_id].append((e.source_id, w_np))

    # --- Build 3 Question Suites ---
    rng = random.Random(42)

    # Suite 1: Original 120 two-endpoint BFS questions (for component ablation diagnosis)
    paper_ids = [p["id"] for p in paper_list if len(adj_plain[p["id"]]) >= 2]
    rng.shuffle(paper_ids)
    suite_bfs: list[dict[str, Any]] = []
    seen_q_pairs: set[tuple[str, str]] = set()
    for src in paper_ids:
        if len(suite_bfs) >= 120:
            break
        vis = {src}
        q: deque[tuple[str, list[str]]] = deque([(src, [src])])
        found: list[str] | None = None
        while q:
            cur, path = q.popleft()
            if len(path) >= 4:
                continue
            for nx in adj_plain[cur]:
                if nx in vis:
                    continue
                vis.add(nx)
                np_ = [*path, nx]
                if (
                    len(np_) in (3, 4)
                    and nx in paper_id_set
                    and (src, nx) not in seen_q_pairs
                    and (nodes[src].domain != nodes[nx].domain or len(np_) == 4)
                ):
                    found = np_
                    break
                q.append((nx, np_))
            if found:
                break
        if found:
            seen_q_pairs.add((src, found[-1]))
            suite_bfs.append(
                {
                    "question": f"How does '{nodes[src].name[:85]}' connect methodologically to '{nodes[found[-1]].name[:85]}'?",
                    "expected_ids": found,
                }
            )

    # Suite 2: Non-Circular Single-Endpoint OpenAlex Reference-Chain Questions
    # Names ONLY ONE citing paper; gold = strictly UNSEEN cited ancestor papers (1-hop & 2-hop citations)!
    citing_papers = [pid for pid, refs in directed_citations.items() if len(refs) >= 1]
    rng.shuffle(citing_papers)
    suite_refchain: list[dict[str, Any]] = []
    for pid in citing_papers:
        if len(suite_refchain) >= 100:
            break
        direct_refs = sorted(set(directed_citations[pid]))
        # Also include 2-hop ancestors (papers cited by the direct references) if present
        ancestors_2hop: list[str] = []
        for r1 in direct_refs:
            for r2 in directed_citations.get(r1, ()):
                if r2 != pid and r2 not in direct_refs and r2 not in ancestors_2hop:
                    ancestors_2hop.append(r2)
        unseen_gold = (direct_refs + ancestors_2hop)[:5]
        if not unseen_gold:
            continue
        p_obj = paper_by_id[pid]
        suite_refchain.append(
            {
                "question": (
                    f"Which earlier foundational papers and prior methods in this corpus does "
                    f"'{p_obj['title']}' directly cite or build upon?"
                ),
                "expected_ids": unseen_gold,  # Excludes pid itself so matching the named title scores 0!
                "seed_paper_id": pid,
                "has_2hop_ancestor": len(ancestors_2hop) > 0,
            }
        )

    # Suite 3: Non-Circular LLM-Written Abstract Synthesis Questions (zero paper titles in prompt!)
    candidate_pairs: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    seen_llm_pairs: set[tuple[str, str]] = set()
    # Half from real citation edges, half from cross-domain 2-hop concept bridges
    for pid, refs in directed_citations.items():
        for r in refs:
            pair = (pid, r) if pid < r else (r, pid)
            if pair not in seen_llm_pairs:
                seen_llm_pairs.add(pair)
                candidate_pairs.append((paper_by_id[pid], paper_by_id[r], "citation_edge"))
    for src in paper_ids:
        for nb in adj_plain[src]:
            if nb.startswith("concept_"):
                for nb2 in adj_plain[nb]:
                    if nb2 in paper_id_set and nb2 != src and nodes[src].domain != nodes[nb2].domain:
                        pair = (src, nb2) if src < nb2 else (nb2, src)
                        if pair not in seen_llm_pairs:
                            seen_llm_pairs.add(pair)
                            candidate_pairs.append((paper_by_id[src], paper_by_id[nb2], "cross_domain_concept"))
                            break
    rng.shuffle(candidate_pairs)
    print(f"  Generating 60 title-free LLM abstract synthesis questions from {len(candidate_pairs)} linked pairs...", flush=True)
    suite_llm = _generate_llm_abstract_questions(candidate_pairs, target_n=60)
    print(
        f"  Suites built: two_endpoint_bfs={len(suite_bfs)}, "
        f"reference_chain_single_endpoint={len(suite_refchain)} "
        f"(2-hop ancestors in {sum(1 for q in suite_refchain if q['has_2hop_ancestor'])}), "
        f"llm_abstract_synthesis={len(suite_llm)}",
        flush=True,
    )

    # Precompute BGE embeddings & BM25 index over all nodes
    nids_ordered = [n.id for n in node_list]
    doc_vecs = embedder.encode([f"{n.name}. {n.description}" for n in node_list])
    comms = detect_research_communities(node_list, edges, max_iters=10)
    comm_vecs = embedder.encode([c.summary for c in comms]) if comms else torch.zeros((0, 384))

    n_docs = len(nids_ordered)
    inv_idx: dict[str, list[tuple[int, int]]] = defaultdict(list)
    df: Counter[str] = Counter()
    dlens: list[int] = []
    for i, n in enumerate(node_list):
        tf = Counter(_TOK_RE.findall(f"{n.name} {n.description}".lower()))
        dlens.append(sum(tf.values()))
        for t, c in tf.items():
            df[t] += 1
            inv_idx[t].append((i, c))
    avgdl = sum(dlens) / max(n_docs, 1)

    def _bm25_top(query: str) -> list[str]:
        sc: dict[int, float] = defaultdict(float)
        for qt in set(_TOK_RE.findall(query.lower())):
            for di, f in inv_idx.get(qt, ()):
                idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                sc[di] += idf * (f * 2.5) / max(f + 1.5 * (0.25 + 0.75 * dlens[di] / avgdl), 1e-9)
        return [nids_ordered[i] for i, _ in sorted(sc.items(), key=lambda kv: kv[1], reverse=True)[:50]]

    def _eval_suite(suite_name: str, questions: list[dict[str, Any]], budget: int = 8) -> dict[str, Any]:
        q_vecs = embedder.encode([q["question"] for q in questions])
        sim_mat = (q_vecs @ doc_vecs.T).numpy()
        q_comm_sims = (q_vecs @ comm_vecs.T).numpy() if comms else None

        methods = (
            "vector_only",
            "bm25_dense_rrf",
            "lightrag_dual",
            "hipporag_ppr",
            "evograph_full",
            "ablation_no_path_stitching",
            "ablation_no_bridge_weight",
            "ablation_no_articulation",
            "evograph_non_pendant_only",
        )
        recs: dict[str, list[float]] = {m: [] for m in methods}
        allhits: dict[str, list[float]] = {m: [] for m in methods}

        for qi, q in enumerate(questions):
            vec_ranked = [nids_ordered[i] for i in sim_mat[qi].argsort()[::-1][:50]]
            bm25_ranked = _bm25_top(q["question"])
            rrf = reciprocal_rank_fusion([vec_ranked, bm25_ranked], k=30)
            rrf_ranked = sorted(rrf.keys(), key=lambda k: rrf[k], reverse=True)

            # LightRAG dual
            low_s = {nid: rrf.get(nid, 0.0) for nid in rrf_ranked[:15]}
            for s in rrf_ranked[:3]:
                for nb in adj_plain.get(s, ())[:6]:
                    low_s[nb] = max(low_s.get(nb, 0.0), 0.75 * rrf.get(s, 0.0))
            low_r = sorted(low_s.keys(), key=lambda k: low_s[k], reverse=True)[:25]
            high_r: list[str] = []
            if q_comm_sims is not None:
                for ci in q_comm_sims[qi].argsort()[::-1][:4]:
                    for mid in comms[int(ci)].member_ids:
                        if mid not in high_r:
                            high_r.append(mid)
                        if len(high_r) >= 25:
                            break
            lr_f = reciprocal_rank_fusion([low_r, high_r], k=30)
            lightrag_pick = sorted(lr_f.keys(), key=lambda k: lr_f[k], reverse=True)[:budget]

            # Seeds: plain vs articulation-boosted
            plain_seeds = rrf_ranked[:4]
            art_seeds = sorted(
                rrf_ranked[:15],
                key=lambda k: rrf.get(k, 0.0) * (1.15 if nodes[k].is_articulation else 1.0),
                reverse=True,
            )[:4]

            def _stitch_scores(seeds: list[str]) -> dict[str, float]:
                st: dict[str, float] = {}
                for i in range(len(seeds)):
                    for j in range(i + 1, len(seeds)):
                        for pn in _shortest_path_nodes(seeds[i], seeds[j], adj_plain, max_depth=3):
                            st[pn] = st.get(pn, 0.0) + 0.12
                return st

            ppr_u_plain = compute_local_ppr_acl(plain_seeds, adj_uniform, alpha=0.20, epsilon=1e-4)
            ppr_u_art = compute_local_ppr_acl(art_seeds, adj_uniform, alpha=0.20, epsilon=1e-4)
            ppr_b_art = compute_local_ppr_acl(art_seeds, adj_bridge_all, alpha=0.20, epsilon=1e-4)
            ppr_b_plain = compute_local_ppr_acl(plain_seeds, adj_bridge_all, alpha=0.20, epsilon=1e-4)
            ppr_np_art = compute_local_ppr_acl(art_seeds, adj_bridge_nonpendant, alpha=0.20, epsilon=1e-4)

            st_art = _stitch_scores(art_seeds)
            st_plain = _stitch_scores(plain_seeds)

            def _rank(ppr: dict[str, float], st: dict[str, float]) -> list[str]:
                cands = set(ppr) | set(st) | set(rrf_ranked[:15])
                sc = {c: ppr.get(c, 0.0) + 0.5 * rrf.get(c, 0.0) + st.get(c, 0.0) for c in cands}
                return sorted(sc.keys(), key=lambda k: sc[k], reverse=True)[:budget]

            picks = {
                "vector_only": vec_ranked[:budget],
                "bm25_dense_rrf": rrf_ranked[:budget],
                "lightrag_dual": lightrag_pick,
                "hipporag_ppr": _rank(ppr_u_plain, {}),
                "evograph_full": _rank(ppr_b_art, st_art),
                "ablation_no_path_stitching": _rank(ppr_b_art, {}),
                "ablation_no_bridge_weight": _rank(ppr_u_art, st_art),
                "ablation_no_articulation": _rank(ppr_b_plain, st_plain),
                "evograph_non_pendant_only": _rank(ppr_np_art, st_art),
            }

            exp = set(q["expected_ids"])
            for m in methods:
                got = set(picks[m])
                recs[m].append(len(got & exp) / max(len(exp), 1))
                allhits[m].append(1.0 if exp.issubset(got) else 0.0)

        rows = []
        print(f"\n  --- 300-Paper Suite: {suite_name} (n={len(questions)}, B={budget}) ---", flush=True)
        for m in methods:
            r_mean = sum(recs[m]) / len(questions)
            h_mean = sum(allhits[m]) / len(questions)
            rows.append({"method": m, "recall_at_8": round(r_mean, 4), "all_hit_at_8": round(h_mean, 4)})
            print(f"    {m:28s} | Recall@8={r_mean:.4f} | AllHit@8={h_mean:.4f}", flush=True)

        # Paired bootstrap tests vs key baselines & ablations
        comparisons = [
            ("evograph_full", "bm25_dense_rrf"),
            ("evograph_full", "hipporag_ppr"),
            ("evograph_full", "ablation_no_path_stitching"),
            ("evograph_full", "ablation_no_bridge_weight"),
            ("ablation_no_path_stitching", "hipporag_ppr"),
            ("evograph_non_pendant_only", "hipporag_ppr"),
        ]
        stats = []
        for a, b in comparisons:
            pb = paired_bootstrap_test(recs[a], recs[b], n_boot=5000, seed=42)
            stats.append({"a": a, "b": b, **pb})
        ph = holm_bonferroni([s["p_raw"] for s in stats])
        for s, phv in zip(stats, ph, strict=True):
            s["p_holm"] = phv
            s["significant_0_05"] = phv < 0.05
        return {"n_questions": len(questions), "budget": budget, "methods": rows, "paired_tests": stats}

    return {
        "graph_topology": {
            "total_nodes": len(node_list),
            "papers": len(paper_list),
            "concepts": len(kept_concepts),
            **bstats,
        },
        "suite_1_two_endpoint_bfs_ablation": _eval_suite("two_endpoint_bfs", suite_bfs, budget=8),
        "suite_2_reference_chain_single_endpoint": _eval_suite("reference_chain_single_endpoint", suite_refchain, budget=8),
        "suite_3_llm_abstract_synthesis": _eval_suite("llm_abstract_synthesis", suite_llm, budget=8),
        "sample_llm_questions": [q["question"] for q in suite_llm[:8]],
    }


def run_part_bc_pendant_test_and_public_failure_audit(embedder: BatchedBGEEmbedder) -> dict[str, Any]:
    print("\n=== [Audit 3 / Part B & C] Non-Pendant Bridge Hypothesis & Public 50-Failure Taxonomy ===", flush=True)
    datasets_out: dict[str, Any] = {}
    public_failures: list[dict[str, Any]] = []

    for ds_name in ("hotpotqa", "2wikimultihopqa", "musique"):
        t0 = time.perf_counter()
        questions, corpus = _load_benchmark_samples(ds_name, n_questions=200)
        titles, title_to_idx, edges, bridge_ids, art_ids, _ = _build_wiki_entity_graph(corpus)
        bstats = _bridge_topology_stats(edges, bridge_ids)
        non_pendant_ids = bstats.pop("non_pendant_ids")

        print(
            f"\n  [{ds_name}] pooled_distractor_nodes={len(titles)}, |E|={len(edges)}, "
            f"bridges={bstats['total_tarjan_bridges']} "
            f"(pendant deg-1={bstats['pendant_bridges_deg1']} [{bstats['pendant_bridge_fraction']*100:.1f}%], "
            f"non-pendant deg>=2={bstats['non_pendant_bridges_deg2plus']} [{bstats['non_pendant_bridge_fraction']*100:.1f}%])",
            flush=True,
        )

        adj_plain: dict[str, list[str]] = {t: [] for t in titles}
        adj_uniform: dict[str, list[tuple[str, float]]] = {t: [] for t in titles}
        adj_all_bridges: dict[str, list[tuple[str, float]]] = {t: [] for t in titles}
        adj_non_pendant: dict[str, list[tuple[str, float]]] = {t: [] for t in titles}
        for e in edges:
            adj_plain[e.source_id].append(e.target_id)
            adj_plain[e.target_id].append(e.source_id)
            adj_uniform[e.source_id].append((e.target_id, 1.0))
            adj_uniform[e.target_id].append((e.source_id, 1.0))
            w_all = 1.6 if (e.is_bridge or e.is_cross_domain) else 1.0
            w_np = 1.6 if (e.id in non_pendant_ids or e.is_cross_domain) else 1.0
            adj_all_bridges[e.source_id].append((e.target_id, w_all))
            adj_all_bridges[e.target_id].append((e.source_id, w_all))
            adj_non_pendant[e.source_id].append((e.target_id, w_np))
            adj_non_pendant[e.target_id].append((e.source_id, w_np))

        doc_vecs = embedder.encode([f"{t}. {corpus[t]}" for t in titles])
        q_vecs = embedder.encode([q["question"] for q in questions])
        sim_mat = (q_vecs @ doc_vecs.T).numpy()

        # BM25
        n_docs = len(titles)
        inv_idx: dict[str, list[tuple[int, int]]] = defaultdict(list)
        df: Counter[str] = Counter()
        dlens: list[int] = []
        for i, t in enumerate(titles):
            tf = Counter(_TOK_RE.findall(f"{t} {corpus[t]}".lower()))
            dlens.append(sum(tf.values()))
            for tok, c in tf.items():
                df[tok] += 1
                inv_idx[tok].append((i, c))
        avgdl = sum(dlens) / max(n_docs, 1)

        def _bm25_top(query: str) -> list[str]:
            sc: dict[int, float] = defaultdict(float)
            for qt in set(_TOK_RE.findall(query.lower())):
                for di, f in inv_idx.get(qt, ()):
                    idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                    sc[di] += idf * (f * 2.5) / max(f + 1.5 * (0.25 + 0.75 * dlens[di] / avgdl), 1e-9)
            return [titles[i] for i, _ in sorted(sc.items(), key=lambda kv: kv[1], reverse=True)[:50]]

        methods = (
            "bm25_dense_rrf",
            "hipporag_ppr",
            "evograph_all_bridges",
            "evograph_non_pendant_bridges",
            "evograph_non_pendant_no_stitch",
        )
        per_b: dict[int, dict[str, dict[str, list[float]]]] = {
            b: {m: {"recall": [], "all_hit": []} for m in methods} for b in (5, 10)
        }

        ds_fail_cap = 35 if ds_name == "musique" else (15 if ds_name == "hotpotqa" else 0)
        ds_fail_count = 0

        for qi, q in enumerate(questions):
            vec_ranked = [titles[i] for i in sim_mat[qi].argsort()[::-1][:50]]
            bm25_ranked = _bm25_top(q["question"])
            rrf = reciprocal_rank_fusion([vec_ranked, bm25_ranked], k=30)
            rrf_ranked = sorted(rrf.keys(), key=lambda k: rrf[k], reverse=True)

            plain_seeds = rrf_ranked[:4]
            art_seeds = sorted(
                rrf_ranked[:15],
                key=lambda k: rrf.get(k, 0.0) * (1.15 if k in art_ids else 1.0),
                reverse=True,
            )[:4]

            ppr_u = compute_local_ppr_acl(plain_seeds, adj_uniform, alpha=0.20, epsilon=1e-4)
            ppr_all = compute_local_ppr_acl(art_seeds, adj_all_bridges, alpha=0.20, epsilon=1e-4)
            ppr_np = compute_local_ppr_acl(art_seeds, adj_non_pendant, alpha=0.20, epsilon=1e-4)

            st_art: dict[str, float] = {}
            for i in range(len(art_seeds)):
                for j in range(i + 1, len(art_seeds)):
                    for pn in _shortest_path_nodes(art_seeds[i], art_seeds[j], adj_plain, max_depth=3):
                        st_art[pn] = st_art.get(pn, 0.0) + 0.12

            def _full_rank(ppr: dict[str, float], st: dict[str, float]) -> list[str]:
                cands = set(ppr) | set(st) | set(rrf_ranked[:20])
                sc = {c: ppr.get(c, 0.0) + 0.5 * rrf.get(c, 0.0) + st.get(c, 0.0) for c in cands}
                return sorted(sc.keys(), key=lambda k: sc[k], reverse=True)

            ranked_all = {
                "bm25_dense_rrf": rrf_ranked,
                "hipporag_ppr": _full_rank(ppr_u, {}),
                "evograph_all_bridges": _full_rank(ppr_all, st_art),
                "evograph_non_pendant_bridges": _full_rank(ppr_np, st_art),
                "evograph_non_pendant_no_stitch": _full_rank(ppr_np, {}),
            }

            gold = set(q["gold_titles"])
            for b in (5, 10):
                for m in methods:
                    got = set(ranked_all[m][:b])
                    per_b[b][m]["recall"].append(len(got & gold) / max(len(gold), 1))
                    per_b[b][m]["all_hit"].append(1.0 if gold.issubset(got) else 0.0)

            # Part C: Public 50-failure taxonomy (strictly on public datasets at B=5)
            np_rank = ranked_all["evograph_non_pendant_bridges"]
            got5 = set(np_rank[:5])
            if ds_fail_count < ds_fail_cap and not gold.issubset(got5):
                missing = sorted(gold - got5)
                gold_in_seeds = set(art_seeds) & gold
                if not gold_in_seeds:
                    bucket = "wrong_seed"
                else:
                    # Check if ANY missing gold doc is reachable in <=2 hops from any gold seed
                    reachable_2hop = set(gold_in_seeds)
                    for gs in gold_in_seeds:
                        for n1 in adj_plain.get(gs, ()):
                            reachable_2hop.add(n1)
                            for n2 in adj_plain.get(n1, ()):
                                reachable_2hop.add(n2)
                    if any(m_id not in reachable_2hop for m_id in missing):
                        bucket = "missing_mention_edge"
                    elif all(m_id in np_rank[:15] for m_id in missing):
                        bucket = "budget_truncation"
                    else:
                        bucket = "missed_hop_ranking"
                public_failures.append(
                    {
                        "dataset": ds_name,
                        "qid": q["qid"],
                        "qtype": q["qtype"],
                        "bucket": bucket,
                        "gold_count": len(gold),
                        "missing_count": len(missing),
                    }
                )
                ds_fail_count += 1

        ds_res: dict[str, Any] = {"topology": {"nodes": len(titles), **bstats}, "budgets": {}}
        for b in (5, 10):
            rows = []
            for m in methods:
                r = sum(per_b[b][m]["recall"]) / len(questions)
                h = sum(per_b[b][m]["all_hit"]) / len(questions)
                rows.append({"method": m, "recall": round(r, 4), "all_support_hit": round(h, 4)})
            pb_np_vs_all = paired_bootstrap_test(
                per_b[b]["evograph_non_pendant_bridges"]["recall"],
                per_b[b]["evograph_all_bridges"]["recall"],
                n_boot=5000,
                seed=42,
            )
            pb_np_vs_hippo = paired_bootstrap_test(
                per_b[b]["evograph_non_pendant_bridges"]["recall"],
                per_b[b]["hipporag_ppr"]["recall"],
                n_boot=5000,
                seed=42,
            )
            ds_res["budgets"][f"B={b}"] = {
                "methods": rows,
                "non_pendant_vs_all_bridges": pb_np_vs_all,
                "non_pendant_vs_hipporag": pb_np_vs_hippo,
            }
            print(
                f"    [{ds_name} B={b}] "
                + " | ".join(f"{r['method']}={r['recall']:.4f}" for r in rows),
                flush=True,
            )
        ds_res["elapsed_s"] = round(time.perf_counter() - t0, 1)
        datasets_out[ds_name] = ds_res

    bucket_counts = Counter(f["bucket"] for f in public_failures)
    n_fail = len(public_failures)
    failure_summary = {
        "total_public_failures_audited": n_fail,
        "composition": {"musique": sum(1 for f in public_failures if f["dataset"] == "musique"), "hotpotqa": sum(1 for f in public_failures if f["dataset"] == "hotpotqa")},
        "bucket_counts": dict(bucket_counts),
        "bucket_percentages": {k: round(v / max(n_fail, 1) * 100.0, 1) for k, v in bucket_counts.items()},
    }
    print(f"\n  Public 50-Failure Taxonomy (B=5): {failure_summary['bucket_percentages']}", flush=True)
    return {"public_datasets": datasets_out, "public_50_failure_taxonomy": failure_summary}


def main() -> None:
    for pvar in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ.pop(pvar, None)

    embedder = BatchedBGEEmbedder()
    part_a = run_part_a_300paper_ablation_and_noncircular(embedder)
    part_bc = run_part_bc_pendant_test_and_public_failure_audit(embedder)

    out_path = Path("data/experiments/audit3_noncircular_and_pendant_exact.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "part_a_300paper_ablation_and_noncircular": part_a,
                "part_bc_pendant_bridge_and_public_failures": part_bc,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
