# ruff: noqa: B023, E402, E501
"""Audit 4 Items 1 & 3: Dev-Tuned Query-Type Regime Router & Public Entity-Co-Mention Edge Upgrade.

Part 1 (Query-Type Regime Router):
  - Classifies every query purely from already-computed seed confidence scores
    `conf(q, v) = 0.50 * dense_cosine(q, v) + 0.50 * title_token_overlap(q, v)`:
      * >= 2 confident seeds -> Non-pendant PPR + shortest-path stitching
      * == 1 confident seed  -> 1-hop neighbor expansion (LightRAG-style dual fusion)
      * 0 confident seeds    -> Non-pendant PPR + BM25+Dense WITHOUT path stitching
  - Tunes the single confidence threshold `tau_seed` strictly on a 30% stratified dev split
    (84 queries across all 3 suites on the 300-paper OpenAlex graph), freezes `tau_seed*`,
    and evaluates on:
      (a) the disjoint 70% held-out test split (196 queries),
      (b) all 3 full suites at B=8 (paired bootstrap + Holm vs evograph_full / hipporag / lightrag / bm25+dense),
      (c) all 3 public pooled distractor benchmarks (HotpotQA, 2WikiMultiHopQA, MuSiQue) at B=5 & B=10
          with ZERO re-tuning of `tau_seed*`.

Part 2 (Fixing 38% Missing Entity-Mention Edges on Public Benchmarks):
  - Upgrades Wikipedia graph construction with zero-leakage:
      (1) shared rare multi-word proper-noun co-mention edges (2 <= df <= 6),
      (2) unambiguous stripped-prefix/alias title matching, and
      (3) high-precision BGE semantic entity-resolution links for isolated degree-0 passages (cos >= 0.82).
  - Measures BEFORE vs. AFTER recall@5, recall@10, all-support hit, paired bootstrap delta,
    and reruns the public 50-failure taxonomy to verify the drop in `missing_mention_edge`.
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

import torch
from scripts.run_audit3_noncircular_graph_and_pendant import (
    _bridge_topology_stats,
    _fetch_or_load_300_papers,
    _generate_llm_abstract_questions,
)
from scripts.run_tier1_stats_and_abstention import holm_bonferroni, paired_bootstrap_test
from scripts.run_tier2_public_benchmarks import (
    BatchedBGEEmbedder,
    _build_wiki_entity_graph,
    _load_benchmark_samples,
    _shortest_path_nodes,
)

from evograph.graph.ontology import Domain, EntityType, EvolutionaryEdge, GraphNode, RelationType
from evograph.graph.tarjan import TarjanStructuralEngine
from evograph.ingestion.embeddings import reciprocal_rank_fusion
from evograph.retrieval.communities import compute_local_ppr_acl, detect_research_communities
from evograph.retrieval.retrievers import (
    QueryRegime,
    classify_query_regime,
    compute_seed_confidence,
)

_TOK_RE = re.compile(r"[a-z0-9]{2,}")
_PROPER_PHRASE_RE = re.compile(
    r"\b[A-Z][a-zA-Z0-9'-]+(?:\s+(?:of|the|de|van|von|la|le|and|for)?\s*[A-Z][a-zA-Z0-9'-]+){1,3}\b"
)
_GENERIC_ENTITY_PHRASES: frozenset[str] = frozenset(
    {
        "united states", "new york", "united kingdom", "los angeles", "world war",
        "north america", "south america", "great britain", "european union",
        "soviet union", "prime minister", "high school", "academy award",
        "academy awards", "golden globe", "new zealand", "south africa",
        "united nations", "supreme court", "white house", "san francisco",
    }
)


def _build_enhanced_wiki_entity_graph(
    corpus: dict[str, str],
    doc_vecs: torch.Tensor,
) -> tuple[list[str], list[EvolutionaryEdge], set[str], set[str], list[list[str]], dict[str, int]]:
    """Zero-leakage upgraded Wikipedia entity graph fixing missing entity-mention edges."""
    titles, _, orig_edges, _, _, _ = _build_wiki_entity_graph(corpus)
    edge_pairs: dict[tuple[str, str], str] = {}
    edge_sources: Counter[str] = Counter()
    for e in orig_edges:
        pair = (e.source_id, e.target_id) if e.source_id < e.target_id else (e.target_id, e.source_id)
        edge_pairs[pair] = "verbatim_title_mention"
        edge_sources["verbatim_title_mention"] += 1

    # 1. Alias / stripped-prefix title matching ("The ..." / disambiguated base)
    alias_to_titles: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for t in titles:
        base = re.sub(r"\s*\([^)]*\)$", "", t.lower()).strip()
        stripped = re.sub(r"^(the|a|an)\s+", "", base).strip()
        for variant in {base, stripped}:
            toks = _TOK_RE.findall(variant)
            if len(variant) >= 5 and len(toks) >= 2:
                anchor = max(toks, key=len)
                alias_to_titles[anchor].append((t, variant))

    for src in titles:
        text_low = corpus[src].lower()
        text_toks = set(_TOK_RE.findall(text_low))
        for tok in text_toks:
            for dst, var in alias_to_titles.get(tok, ()):
                if dst == src:
                    continue
                pair = (src, dst) if src < dst else (dst, src)
                if pair not in edge_pairs and var in text_low and re.search(rf"\b{re.escape(var)}\b", text_low):
                    edge_pairs[pair] = "alias_title_match"
                    edge_sources["alias_title_match"] += 1

    # Precompute original verbatim title-mention degree so co-mentions repair sparse/isolated
    # passages (deg <= 1) without polluting already-dense exact hyperlink clusters.
    orig_deg: Counter[str] = Counter()
    for u, v in edge_pairs:
        orig_deg[u] += 1
        orig_deg[v] += 1

    # 2. High-precision rare multi-word proper-noun entity co-mention edges (2 <= df <= 4)
    #    gated to repair disconnected/pendant passages (min(orig_deg[u], orig_deg[v]) <= 1)
    phrase_to_docs: dict[str, list[str]] = defaultdict(list)
    for t in titles:
        text = f"{t}. {corpus[t]}"
        seen_in_doc: set[str] = set()
        for m in _PROPER_PHRASE_RE.findall(text):
            norm = " ".join(m.lower().split())
            if len(norm) < 6 or norm in _GENERIC_ENTITY_PHRASES or norm in seen_in_doc:
                continue
            seen_in_doc.add(norm)
            phrase_to_docs[norm].append(t)

    for docs in phrase_to_docs.values():
        if 2 <= len(docs) <= 4:
            for i in range(len(docs)):
                for j in range(i + 1, len(docs)):
                    u, v = docs[i], docs[j]
                    if min(orig_deg[u], orig_deg[v]) > 1:
                        continue
                    pair = (u, v) if u < v else (v, u)
                    if pair not in edge_pairs:
                        edge_pairs[pair] = "rare_entity_comention"
                        edge_sources["rare_entity_comention"] += 1

    # 3. High-precision BGE semantic entity-resolution links ONLY for isolated degree-0 passages
    deg_now: Counter[str] = Counter()
    for u, v in edge_pairs:
        deg_now[u] += 1
        deg_now[v] += 1
    isolated_idxs = [i for i, t in enumerate(titles) if deg_now[t] == 0]
    if isolated_idxs:
        sim_iso = (doc_vecs[isolated_idxs] @ doc_vecs.T).numpy()
        for row_i, doc_i in enumerate(isolated_idxs):
            row = sim_iso[row_i]
            row[doc_i] = -1.0
            top_j = int(row.argmax())
            if float(row[top_j]) >= 0.82:
                u, v = titles[doc_i], titles[top_j]
                pair = (u, v) if u < v else (v, u)
                if pair not in edge_pairs:
                    edge_pairs[pair] = "bge_isolated_entity_link"
                    edge_sources["bge_isolated_entity_link"] += 1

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
            evidence=kind,
        )
        for (u, v), kind in sorted(edge_pairs.items())
    ]

    tarjan_res = TarjanStructuralEngine().analyze(nodes, edges)
    comms = detect_research_communities(nodes, edges, max_iters=10)
    node_comm: dict[str, int] = {}
    comm_groups: list[list[str]] = []
    for c in comms:
        comm_groups.append(c.member_ids)
        for mid in c.member_ids:
            node_comm[mid] = c.community_id
    for e in edges:
        e.is_bridge = e.id in tarjan_res.bridge_edge_ids
        e.is_cross_domain = node_comm.get(e.source_id, -1) != node_comm.get(e.target_id, -2)

    return titles, edges, tarjan_res.bridge_edge_ids, tarjan_res.articulation_node_ids, comm_groups, dict(edge_sources)


def _route_and_retrieve(
    *,
    query: str,
    rrf: dict[str, float],
    rrf_ranked: list[str],
    sim_row: Any,
    id_to_idx: dict[str, int],
    id_to_name: dict[str, str],
    adj_plain: dict[str, list[str]],
    adj_non_pendant: dict[str, list[tuple[str, float]]],
    art_ids: set[str],
    comm_groups: list[list[str]],
    q_comm_sims: Any,
    tau_seed: float,
    budget: int,
    max_stitch_depth: int = 3,
    exclude_concepts_for_1hop: bool = False,
    edge_base_weights: dict[tuple[str, str], float] | None = None,
) -> tuple[list[str], QueryRegime]:
    """Query-type regime router using ONLY already-computed dense cosines & lexical title overlap."""
    q_toks = set(_TOK_RE.findall(query.lower()))
    cand_pool = rrf_ranked[:20]
    confs = [
        (
            nid,
            compute_seed_confidence(
                q_toks,
                id_to_name[nid],
                float(sim_row[id_to_idx[nid]]),
            ),
        )
        for nid in cand_pool
    ]
    regime, confident_seeds = classify_query_regime(
        confs,
        confidence_threshold=tau_seed,
        candidate_titles=id_to_name,
    )

    if regime == QueryRegime.MULTI_ENDPOINT:
        # >= 2 confident seeds -> non-pendant PPR + shortest-path stitching between confident seeds
        seeds = confident_seeds[:4]
        if len(seeds) < 4:
            for s in rrf_ranked[:10]:
                if s not in seeds:
                    seeds.append(s)
                if len(seeds) >= 4:
                    break
        ppr = compute_local_ppr_acl(seeds, adj_non_pendant, alpha=0.20, epsilon=1e-4)
        st: dict[str, float] = {}
        for i in range(len(seeds)):
            for j in range(i + 1, len(seeds)):
                for pn in _shortest_path_nodes(seeds[i], seeds[j], adj_plain, max_depth=max_stitch_depth):
                    st[pn] = st.get(pn, 0.0) + 0.12
        cands = set(ppr) | set(st) | set(rrf_ranked[:20])
        sc = {c: ppr.get(c, 0.0) + 0.5 * rrf.get(c, 0.0) + st.get(c, 0.0) for c in cands}
        return sorted(sc.keys(), key=lambda k: sc[k], reverse=True)[:budget], regime

    if regime == QueryRegime.SINGLE_ENDPOINT:
        # == 1 confident seed -> 1-hop neighbor expansion (LightRAG-style dual fusion)
        low_s = {nid: rrf.get(nid, 0.0) for nid in rrf_ranked[:15]}
        anchor_seeds = [confident_seeds[0], *[s for s in rrf_ranked[:3] if s != confident_seeds[0]]][:3]
        for s_idx, s in enumerate(anchor_seeds):
            nbs = adj_plain.get(s, ())
            def _ew(u: str, v: str) -> float:
                if edge_base_weights is None:
                    return 1.0
                pair = (u, v) if u < v else (v, u)
                return edge_base_weights.get(pair, 1.0)
            if exclude_concepts_for_1hop:
                # Prioritize direct paper neighbors, then concept neighbors
                nbs = sorted(nbs, key=lambda x: (x.startswith("concept_"), -_ew(s, x), -float(sim_row[id_to_idx[x]])))
            else:
                # Prioritize exact title-mention edges (w=1.0) over soft co-mention edges (w=0.35)
                nbs = sorted(nbs, key=lambda x: (-_ew(s, x), -float(sim_row[id_to_idx[x]])))
            cap = 8 if s_idx == 0 else 4
            weight = 0.85 if s_idx == 0 else 0.70
            for nb in nbs[:cap]:
                ew = _ew(s, nb)
                low_s[nb] = max(low_s.get(nb, 0.0), weight * ew * rrf.get(s, 0.0))
        low_r = sorted(low_s.keys(), key=lambda k: low_s[k], reverse=True)[:25]
        high_r: list[str] = []
        if q_comm_sims is not None and comm_groups:
            for ci in q_comm_sims.argsort()[::-1][:4]:
                for mid in comm_groups[int(ci)]:
                    if mid not in high_r:
                        high_r.append(mid)
                    if len(high_r) >= 25:
                        break
        fused = reciprocal_rank_fusion([low_r, high_r], k=30) if high_r else {k: low_s[k] for k in low_r}
        return sorted(fused.keys(), key=lambda k: fused[k], reverse=True)[:budget], regime

    # EXPLORATORY (0 confident seeds) -> non-pendant PPR + BM25+Dense WITHOUT path stitching
    e_seeds = sorted(
        rrf_ranked[:15],
        key=lambda k: rrf.get(k, 0.0) * (1.15 if k in art_ids else 1.0),
        reverse=True,
    )[:4]
    ppr = compute_local_ppr_acl(e_seeds, adj_non_pendant, alpha=0.20, epsilon=1e-4)
    cands = set(ppr) | set(rrf_ranked[:20])
    sc = {c: ppr.get(c, 0.0) + 0.5 * rrf.get(c, 0.0) for c in cands}
    return sorted(sc.keys(), key=lambda k: sc[k], reverse=True)[:budget], regime


def run_part_1_300paper_router(embedder: BatchedBGEEmbedder) -> tuple[float, dict[str, Any]]:
    print("\n=== [Audit 4 / Part 1] Query-Type Regime Router on 300-Paper OpenAlex Graph (Dev/Test Freeze) ===", flush=True)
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
            id=p["id"], name=p["title"], entity_type=EntityType.PAPER,
            domain=Domain(p["domain"]), description=p["abstract"],
            year=int(p["year"]), source_papers=[p["openalex_id"]],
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
            id=cid, name=c, entity_type=EntityType.CONCEPT, domain=dom,
            description=f"OpenAlex concept '{c}' bridging {len(concept_domains[c])} domains across {concept_counts[c]} papers.",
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
                    edges.append(EvolutionaryEdge(source_id=p["id"], target_id=ref_id, relation_type=RelationType.BRIDGES_TO if is_cross else RelationType.CITES, evidence="OpenAlex citation", is_cross_domain=is_cross))
        for c in p["concepts"]:
            if c in kept_concepts:
                cid = "concept_" + re.sub(r"[^a-z0-9]+", "_", c.lower()).strip("_")
                pair = (p["id"], cid) if p["id"] < cid else (cid, p["id"])
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    is_cross = nodes[p["id"]].domain != nodes[cid].domain
                    edges.append(EvolutionaryEdge(source_id=p["id"], target_id=cid, relation_type=RelationType.BRIDGES_TO if is_cross else RelationType.USES_METHOD, evidence=f"OpenAlex concept ({c})", is_cross_domain=is_cross))

    node_list = list(nodes.values())
    tarjan_res = TarjanStructuralEngine().analyze(node_list, edges)
    bstats = _bridge_topology_stats(edges, tarjan_res.bridge_edge_ids)
    non_pendant_ids = bstats.pop("non_pendant_ids")
    art_ids = set(tarjan_res.articulation_node_ids)
    for e in edges:
        e.is_bridge = e.id in tarjan_res.bridge_edge_ids

    adj_plain: dict[str, list[str]] = {n.id: [] for n in node_list}
    adj_uniform: dict[str, list[tuple[str, float]]] = {n.id: [] for n in node_list}
    adj_all_bridges: dict[str, list[tuple[str, float]]] = {n.id: [] for n in node_list}
    adj_non_pendant: dict[str, list[tuple[str, float]]] = {n.id: [] for n in node_list}
    for e in edges:
        adj_plain[e.source_id].append(e.target_id)
        adj_plain[e.target_id].append(e.source_id)
        adj_uniform[e.source_id].append((e.target_id, 1.0))
        adj_uniform[e.target_id].append((e.source_id, 1.0))
        w_all = 1.8 if (e.is_bridge or e.is_cross_domain) else 1.0
        w_np = 1.8 if (e.id in non_pendant_ids or e.is_cross_domain) else 1.0
        adj_all_bridges[e.source_id].append((e.target_id, w_all))
        adj_all_bridges[e.target_id].append((e.source_id, w_all))
        adj_non_pendant[e.source_id].append((e.target_id, w_np))
        adj_non_pendant[e.target_id].append((e.source_id, w_np))

    # Build the exact same 3 suites as Audit 3 (caching LLM abstract questions for determinism)
    rng = random.Random(42)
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
                if len(np_) in (3, 4) and nx in paper_id_set and (src, nx) not in seen_q_pairs and (nodes[src].domain != nodes[nx].domain or len(np_) == 4):
                    found = np_
                    break
                q.append((nx, np_))
            if found:
                break
        if found:
            seen_q_pairs.add((src, found[-1]))
            suite_bfs.append({"suite": "two_endpoint_bfs", "question": f"How does '{nodes[src].name[:85]}' connect methodologically to '{nodes[found[-1]].name[:85]}'?", "expected_ids": found})

    citing_papers = [pid for pid, refs in directed_citations.items() if len(refs) >= 1]
    rng.shuffle(citing_papers)
    suite_ref: list[dict[str, Any]] = []
    for pid in citing_papers:
        if len(suite_ref) >= 100:
            break
        direct_refs = sorted(set(directed_citations[pid]))
        anc_2: list[str] = []
        for r1 in direct_refs:
            for r2 in directed_citations.get(r1, ()):
                if r2 != pid and r2 not in direct_refs and r2 not in anc_2:
                    anc_2.append(r2)
        unseen_gold = (direct_refs + anc_2)[:5]
        if unseen_gold:
            suite_ref.append({"suite": "reference_chain_single_endpoint", "question": f"Which earlier foundational papers and prior methods in this corpus does '{paper_by_id[pid]['title']}' directly cite or build upon?", "expected_ids": unseen_gold})

    llm_cache = Path("data/experiments/openalex_llm_abstract_60q_cache.json")
    if llm_cache.exists():
        suite_llm = json.loads(llm_cache.read_text(encoding="utf-8"))
        print(f"  Loaded {len(suite_llm)} cached LLM abstract synthesis questions", flush=True)
    else:
        cand_pairs: list[tuple[dict[str, Any], dict[str, Any], str]] = []
        seen_lp: set[tuple[str, str]] = set()
        for pid, refs in directed_citations.items():
            for r in refs:
                pair = (pid, r) if pid < r else (r, pid)
                if pair not in seen_lp:
                    seen_lp.add(pair)
                    cand_pairs.append((paper_by_id[pid], paper_by_id[r], "citation_edge"))
        for src in paper_ids:
            for nb in adj_plain[src]:
                if nb.startswith("concept_"):
                    for nb2 in adj_plain[nb]:
                        if nb2 in paper_id_set and nb2 != src and nodes[src].domain != nodes[nb2].domain:
                            pair = (src, nb2) if src < nb2 else (nb2, src)
                            if pair not in seen_lp:
                                seen_lp.add(pair)
                                cand_pairs.append((paper_by_id[src], paper_by_id[nb2], "cross_domain_concept"))
                                break
        rng.shuffle(cand_pairs)
        suite_llm = _generate_llm_abstract_questions(cand_pairs, target_n=60)
        for item in suite_llm:
            item["suite"] = "llm_abstract_synthesis"
        llm_cache.write_text(json.dumps(suite_llm, indent=2), encoding="utf-8")

    # Precompute BGE embeddings, BM25, and communities
    nids_ordered = [n.id for n in node_list]
    id_to_idx = {nid: i for i, nid in enumerate(nids_ordered)}
    id_to_name = {n.id: n.name for n in node_list}
    doc_vecs = embedder.encode([f"{n.name}. {n.description}" for n in node_list])
    comms = detect_research_communities(node_list, edges, max_iters=10)
    comm_groups = [c.member_ids for c in comms]
    comm_vecs = embedder.encode([c.summary for c in comms]) if comms else torch.zeros((0, 384))

    n_docs = len(nids_ordered)
    inv_idx: dict[str, list[tuple[int, int]]] = defaultdict(list)
    df: Counter[str] = Counter()
    dlens: list[int] = []
    for i, n in enumerate(node_list):
        tf = Counter(_TOK_RE.findall(f"{n.name} {n.description}".lower()))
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
        return [nids_ordered[i] for i, _ in sorted(sc.items(), key=lambda kv: kv[1], reverse=True)[:50]]

    # Precompute per-question signals for all 3 suites
    suites_map = {
        "two_endpoint_bfs": suite_bfs,
        "reference_chain_single_endpoint": suite_ref,
        "llm_abstract_synthesis": suite_llm,
    }
    precomp: dict[str, list[dict[str, Any]]] = {}
    for sname, qs in suites_map.items():
        q_vecs = embedder.encode([q["question"] for q in qs])
        sim_mat = (q_vecs @ doc_vecs.T).numpy()
        q_comm_mat = (q_vecs @ comm_vecs.T).numpy() if comms else None
        items = []
        for qi, q in enumerate(qs):
            vec_r = [nids_ordered[i] for i in sim_mat[qi].argsort()[::-1][:50]]
            bm25_r = _bm25_top(q["question"])
            rrf = reciprocal_rank_fusion([vec_r, bm25_r], k=30)
            rrf_r = sorted(rrf.keys(), key=lambda k: rrf[k], reverse=True)
            items.append({
                "q": q,
                "rrf": rrf,
                "rrf_ranked": rrf_r,
                "sim_row": sim_mat[qi],
                "q_comm_row": q_comm_mat[qi] if q_comm_mat is not None else None,
            })
        precomp[sname] = items

    # 30% stratified DEV split / 70% held-out TEST split (zero threshold leakage!)
    dev_indices: dict[str, set[int]] = {}
    for sname, items in precomp.items():
        idxs = list(range(len(items)))
        random.Random(42).shuffle(idxs)
        n_dev = max(1, int(round(0.30 * len(items))))
        dev_indices[sname] = set(idxs[:n_dev])

    # Sweep tau_seed strictly on DEV split
    sweep_rows: list[dict[str, Any]] = []
    best_tau = 0.65
    best_dev_macro = -1.0
    for tau in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85):
        per_s_dev: dict[str, float] = {}
        for sname, items in precomp.items():
            recs = []
            for idx in sorted(dev_indices[sname]):
                it = items[idx]
                got, _ = _route_and_retrieve(
                    query=it["q"]["question"], rrf=it["rrf"], rrf_ranked=it["rrf_ranked"],
                    sim_row=it["sim_row"], id_to_idx=id_to_idx, id_to_name=id_to_name,
                    adj_plain=adj_plain, adj_non_pendant=adj_non_pendant, art_ids=art_ids,
                    comm_groups=comm_groups, q_comm_sims=it["q_comm_row"],
                    tau_seed=tau, budget=8, exclude_concepts_for_1hop=True,
                )
                exp = set(it["q"]["expected_ids"])
                recs.append(len(set(got) & exp) / max(len(exp), 1))
            per_s_dev[sname] = sum(recs) / len(recs)
        macro = sum(per_s_dev.values()) / len(per_s_dev)
        sweep_rows.append({"tau_seed": tau, "dev_macro_recall_at_8": round(macro, 4), **{k: round(v, 4) for k, v in per_s_dev.items()}})
        print(
            f"  Dev sweep tau={tau:.2f} | macro={macro:.4f} | "
            f"two_end={per_s_dev['two_endpoint_bfs']:.4f} | ref_1end={per_s_dev['reference_chain_single_endpoint']:.4f} | "
            f"llm_abs={per_s_dev['llm_abstract_synthesis']:.4f}",
            flush=True,
        )
        if macro > best_dev_macro:
            best_dev_macro = macro
            best_tau = tau

    print(f"  ==> FROZEN tau_seed* = {best_tau:.2f} (dev_macro={best_dev_macro:.4f})", flush=True)

    # Evaluate frozen tau_seed* against all baselines on Held-Out Test (70%) AND Full Suites (100%)
    def _eval_baselines_and_router(split_mode: str) -> dict[str, Any]:
        suite_out: dict[str, Any] = {}
        all_routed: list[float] = []
        all_full: list[float] = []
        all_hippo: list[float] = []
        all_light: list[float] = []
        all_bm25: list[float] = []

        for sname, items in precomp.items():
            use_idxs = [
                i for i in range(len(items))
                if (split_mode == "full") or (split_mode == "heldout_test" and i not in dev_indices[sname])
            ]
            recs: dict[str, list[float]] = {
                m: [] for m in ("bm25_dense_rrf", "lightrag_dual", "hipporag_ppr", "evograph_full", "evograph_routed")
            }
            regime_counts: Counter[str] = Counter()

            for idx in use_idxs:
                it = items[idx]
                rrf = it["rrf"]
                rrf_r = it["rrf_ranked"]
                exp = set(it["q"]["expected_ids"])

                # Baselines
                bm25_p = rrf_r[:8]

                low_s = {nid: rrf.get(nid, 0.0) for nid in rrf_r[:15]}
                for s in rrf_r[:3]:
                    for nb in adj_plain.get(s, ())[:6]:
                        low_s[nb] = max(low_s.get(nb, 0.0), 0.75 * rrf.get(s, 0.0))
                low_r = sorted(low_s.keys(), key=lambda k: low_s[k], reverse=True)[:25]
                high_r: list[str] = []
                if it["q_comm_row"] is not None:
                    for ci in it["q_comm_row"].argsort()[::-1][:4]:
                        for mid in comm_groups[int(ci)]:
                            if mid not in high_r:
                                high_r.append(mid)
                            if len(high_r) >= 25:
                                break
                lr_f = reciprocal_rank_fusion([low_r, high_r], k=30)
                light_p = sorted(lr_f.keys(), key=lambda k: lr_f[k], reverse=True)[:8]

                ppr_u = compute_local_ppr_acl(rrf_r[:4], adj_uniform, alpha=0.20, epsilon=1e-4)
                h_sc = {c: ppr_u.get(c, 0.0) + 0.5 * rrf.get(c, 0.0) for c in set(ppr_u) | set(rrf_r[:15])}
                hippo_p = sorted(h_sc.keys(), key=lambda k: h_sc[k], reverse=True)[:8]

                art_s = sorted(rrf_r[:15], key=lambda k: rrf.get(k, 0.0) * (1.15 if k in art_ids else 1.0), reverse=True)[:4]
                ppr_b = compute_local_ppr_acl(art_s, adj_all_bridges, alpha=0.20, epsilon=1e-4)
                st_b: dict[str, float] = {}
                for i in range(len(art_s)):
                    for j in range(i + 1, len(art_s)):
                        for pn in _shortest_path_nodes(art_s[i], art_s[j], adj_plain, max_depth=3):
                            st_b[pn] = st_b.get(pn, 0.0) + 0.12
                f_sc = {c: ppr_b.get(c, 0.0) + 0.5 * rrf.get(c, 0.0) + st_b.get(c, 0.0) for c in set(ppr_b) | set(st_b) | set(rrf_r[:15])}
                full_p = sorted(f_sc.keys(), key=lambda k: f_sc[k], reverse=True)[:8]

                routed_p, reg = _route_and_retrieve(
                    query=it["q"]["question"], rrf=rrf, rrf_ranked=rrf_r,
                    sim_row=it["sim_row"], id_to_idx=id_to_idx, id_to_name=id_to_name,
                    adj_plain=adj_plain, adj_non_pendant=adj_non_pendant, art_ids=art_ids,
                    comm_groups=comm_groups, q_comm_sims=it["q_comm_row"],
                    tau_seed=best_tau, budget=8, exclude_concepts_for_1hop=True,
                )
                regime_counts[reg.value] += 1

                for m, p_list in (
                    ("bm25_dense_rrf", bm25_p), ("lightrag_dual", light_p),
                    ("hipporag_ppr", hippo_p), ("evograph_full", full_p), ("evograph_routed", routed_p),
                ):
                    recs[m].append(len(set(p_list) & exp) / max(len(exp), 1))

            means = {m: round(sum(v) / len(v), 4) for m, v in recs.items()}
            pb_vs_full = paired_bootstrap_test(recs["evograph_routed"], recs["evograph_full"], n_boot=5000, seed=42)
            suite_out[sname] = {
                "n": len(use_idxs),
                "means_recall_at_8": means,
                "regime_routing_counts": dict(regime_counts),
                "routed_vs_evograph_full": pb_vs_full,
            }
            all_routed.extend(recs["evograph_routed"])
            all_full.extend(recs["evograph_full"])
            all_hippo.extend(recs["hipporag_ppr"])
            all_light.extend(recs["lightrag_dual"])
            all_bm25.extend(recs["bm25_dense_rrf"])
            print(
                f"  [{split_mode:12s} | {sname:31s} n={len(use_idxs):3d}] "
                f"routed={means['evograph_routed']:.4f} | full={means['evograph_full']:.4f} | "
                f"hippo={means['hipporag_ppr']:.4f} | light={means['lightrag_dual']:.4f} | "
                f"bm25={means['bm25_dense_rrf']:.4f} | regimes={dict(regime_counts)}",
                flush=True,
            )

        # Overall macro & pooled paired bootstrap + Holm correction
        pooled_tests = []
        for bname, bvals in (
            ("evograph_full", all_full), ("hipporag_ppr", all_hippo),
            ("lightrag_dual", all_light), ("bm25_dense_rrf", all_bm25),
        ):
            pb = paired_bootstrap_test(all_routed, bvals, n_boot=5000, seed=42)
            pooled_tests.append({"vs": bname, **pb})
        ph = holm_bonferroni([t["p_raw"] for t in pooled_tests])
        for t, phv in zip(pooled_tests, ph, strict=True):
            t["p_holm"] = phv
            t["p_holm_formatted"] = "< 0.01" if phv < 0.01 else f"{phv:.3f}"
            t["significant_0_05"] = phv < 0.05

        macro_by_m = {
            m: round(sum(suite_out[s]["means_recall_at_8"][m] for s in suites_map) / 3.0, 4)
            for m in ("bm25_dense_rrf", "lightrag_dual", "hipporag_ppr", "evograph_full", "evograph_routed")
        }
        print(f"  ==> [{split_mode}] 3-Suite Macro Recall@8: {macro_by_m}", flush=True)
        for t in pooled_tests:
            print(
                f"      Pooled routed vs {t['vs']:15s}: delta={t['delta']:+.4f} "
                f"CI95=[{t['delta_ci95_low']:+.4f}, {t['delta_ci95_high']:+.4f}] p_holm={t['p_holm_formatted']}",
                flush=True,
            )
        return {"per_suite": suite_out, "macro_recall_at_8": macro_by_m, "pooled_paired_bootstrap_holm": pooled_tests}

    res = {
        "dev_sweep": sweep_rows,
        "frozen_tau_seed": best_tau,
        "heldout_test_70pct": _eval_baselines_and_router("heldout_test"),
        "full_suites_100pct": _eval_baselines_and_router("full"),
    }
    return best_tau, res


def run_part_2_public_router_and_entity_edges(embedder: BatchedBGEEmbedder, frozen_tau_seed: float) -> dict[str, Any]:
    print(f"\n=== [Audit 4 / Part 2] Public Benchmarks: Frozen Router (tau={frozen_tau_seed:.2f}) & Entity Co-Mention Edges ===", flush=True)
    out_ds: dict[str, Any] = {}
    failures_before: list[dict[str, Any]] = []
    failures_after: list[dict[str, Any]] = []

    for ds_name in ("hotpotqa", "2wikimultihopqa", "musique"):
        t0 = time.perf_counter()
        questions, corpus = _load_benchmark_samples(ds_name, n_questions=200)
        titles_orig, _, edges_orig, bridge_orig, art_orig, comm_orig = _build_wiki_entity_graph(corpus)
        doc_vecs = embedder.encode([f"{t}. {corpus[t]}" for t in titles_orig])
        q_vecs = embedder.encode([q["question"] for q in questions])
        sim_mat = (q_vecs @ doc_vecs.T).numpy()

        titles_enh, edges_enh, bridge_enh, art_enh, comm_enh, edge_src_counts = _build_enhanced_wiki_entity_graph(corpus, doc_vecs)
        assert titles_orig == titles_enh

        # BM25 (identical for both graphs)
        n_docs = len(titles_orig)
        id_to_idx = {t: i for i, t in enumerate(titles_orig)}
        id_to_name = {t: t for t in titles_orig}
        inv_idx: dict[str, list[tuple[int, int]]] = defaultdict(list)
        df: Counter[str] = Counter()
        dlens: list[int] = []
        for i, t in enumerate(titles_orig):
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
            return [titles_orig[i] for i, _ in sorted(sc.items(), key=lambda kv: kv[1], reverse=True)[:50]]

        def _eval_graph(
            graph_tag: str,
            edges: list[EvolutionaryEdge],
            bridge_ids: set[str],
            art_ids: set[str],
            comm_groups: list[list[str]],
            fail_sink: list[dict[str, Any]],
        ) -> dict[str, Any]:
            bstats = _bridge_topology_stats(edges, bridge_ids)
            non_pendant_ids = bstats.pop("non_pendant_ids")
            adj_plain: dict[str, list[str]] = {t: [] for t in titles_orig}
            adj_uniform: dict[str, list[tuple[str, float]]] = {t: [] for t in titles_orig}
            adj_np: dict[str, list[tuple[str, float]]] = {t: [] for t in titles_orig}
            edge_base_w: dict[tuple[str, str], float] = {}
            for e in edges:
                adj_plain[e.source_id].append(e.target_id)
                adj_plain[e.target_id].append(e.source_id)
                # Edge-source precision weighting: exact title mentions=1.0, soft co-mentions=0.35, BGE fallback=0.25
                base_w = (
                    0.35
                    if e.evidence == "rare_entity_comention"
                    else (0.25 if e.evidence == "bge_isolated_entity_link" else 1.0)
                )
                pair = (e.source_id, e.target_id) if e.source_id < e.target_id else (e.target_id, e.source_id)
                edge_base_w[pair] = base_w
                adj_uniform[e.source_id].append((e.target_id, base_w))
                adj_uniform[e.target_id].append((e.source_id, base_w))
                w_np = base_w * (1.6 if (e.id in non_pendant_ids or e.is_cross_domain) else 1.0)
                adj_np[e.source_id].append((e.target_id, w_np))
                adj_np[e.target_id].append((e.source_id, w_np))

            iso_count = sum(1 for t in titles_orig if not adj_plain[t])
            comm_texts = [" ".join(grp[:8]) for grp in comm_groups]
            comm_vecs = embedder.encode(comm_texts) if comm_texts else torch.zeros((0, 384))
            q_comm_mat = (q_vecs @ comm_vecs.T).numpy() if comm_texts else None

            methods = ("bm25_dense_rrf", "hipporag_ppr", "evograph_non_pendant_no_stitch", "evograph_routed")
            per_b: dict[int, dict[str, dict[str, list[float]]]] = {
                b: {m: {"recall": [], "all_hit": []} for m in methods} for b in (5, 10)
            }
            regimes: Counter[str] = Counter()
            fail_cap = 35 if ds_name == "musique" else (15 if ds_name == "hotpotqa" else 0)
            fail_n = 0

            for qi, q in enumerate(questions):
                vec_r = [titles_orig[i] for i in sim_mat[qi].argsort()[::-1][:50]]
                bm25_r = _bm25_top(q["question"])
                rrf = reciprocal_rank_fusion([vec_r, bm25_r], k=30)
                rrf_r = sorted(rrf.keys(), key=lambda k: rrf[k], reverse=True)

                ppr_u = compute_local_ppr_acl(rrf_r[:4], adj_uniform, alpha=0.20, epsilon=1e-4)
                h_rank = sorted(set(ppr_u) | set(rrf_r[:20]), key=lambda c: ppr_u.get(c, 0.0) + 0.5 * rrf.get(c, 0.0), reverse=True)

                art_s = sorted(rrf_r[:15], key=lambda k: rrf.get(k, 0.0) * (1.15 if k in art_ids else 1.0), reverse=True)[:4]
                ppr_np = compute_local_ppr_acl(art_s, adj_np, alpha=0.20, epsilon=1e-4)
                np_rank = sorted(set(ppr_np) | set(rrf_r[:20]), key=lambda c: ppr_np.get(c, 0.0) + 0.5 * rrf.get(c, 0.0), reverse=True)

                routed_15, reg = _route_and_retrieve(
                    query=q["question"], rrf=rrf, rrf_ranked=rrf_r, sim_row=sim_mat[qi],
                    id_to_idx=id_to_idx, id_to_name=id_to_name, adj_plain=adj_plain,
                    adj_non_pendant=adj_np, art_ids=art_ids, comm_groups=comm_groups,
                    q_comm_sims=q_comm_mat[qi] if q_comm_mat is not None else None,
                    tau_seed=frozen_tau_seed, budget=15, exclude_concepts_for_1hop=False,
                    edge_base_weights=edge_base_w,
                )
                regimes[reg.value] += 1

                gold = set(q["gold_titles"])
                for b in (5, 10):
                    for m, rnk in (
                        ("bm25_dense_rrf", rrf_r), ("hipporag_ppr", h_rank),
                        ("evograph_non_pendant_no_stitch", np_rank), ("evograph_routed", routed_15),
                    ):
                        got = set(rnk[:b])
                        per_b[b][m]["recall"].append(len(got & gold) / max(len(gold), 1))
                        per_b[b][m]["all_hit"].append(1.0 if gold.issubset(got) else 0.0)

                # Failure audit on `evograph_non_pendant_no_stitch` at B=5 (apples-to-apples with Audit 3!)
                got5 = set(np_rank[:5])
                if fail_n < fail_cap and not gold.issubset(got5):
                    missing = sorted(gold - got5)
                    gold_in_seeds = set(art_s) & gold
                    if not gold_in_seeds:
                        bucket = "wrong_seed"
                    else:
                        reach2 = set(gold_in_seeds)
                        for gs in gold_in_seeds:
                            for n1 in adj_plain.get(gs, ()):
                                reach2.add(n1)
                                for n2 in adj_plain.get(n1, ()):
                                    reach2.add(n2)
                        if any(mid not in reach2 for mid in missing):
                            bucket = "missing_mention_edge"
                        elif all(mid in np_rank[:15] for mid in missing):
                            bucket = "budget_truncation"
                        else:
                            bucket = "missed_hop_ranking"
                    fail_sink.append({"dataset": ds_name, "qid": q["qid"], "bucket": bucket})
                    fail_n += 1

            summary = {}
            for b in (5, 10):
                summary[f"B={b}"] = {
                    m: {
                        "recall": round(sum(per_b[b][m]["recall"]) / len(questions), 4),
                        "all_hit": round(sum(per_b[b][m]["all_hit"]) / len(questions), 4),
                    }
                    for m in methods
                }
            print(
                f"  [{ds_name:15s} | {graph_tag:8s}] |E|={len(edges):5d} iso={iso_count:4d} "
                f"| B=5 routed={summary['B=5']['evograph_routed']['recall']:.4f} np={summary['B=5']['evograph_non_pendant_no_stitch']['recall']:.4f} hippo={summary['B=5']['hipporag_ppr']['recall']:.4f} "
                f"| B=10 routed={summary['B=10']['evograph_routed']['recall']:.4f} np={summary['B=10']['evograph_non_pendant_no_stitch']['recall']:.4f} hippo={summary['B=10']['hipporag_ppr']['recall']:.4f}",
                flush=True,
            )
            return {
                "edges": len(edges),
                "isolated_nodes": iso_count,
                "bridge_topology": bstats,
                "regime_counts": dict(regimes),
                "summary": summary,
                "_per_b": per_b,
            }

        res_orig = _eval_graph("original", edges_orig, bridge_orig, art_orig, comm_orig, failures_before)
        res_enh = _eval_graph("enhanced", edges_enh, bridge_enh, art_enh, comm_enh, failures_after)

        # Paired bootstrap: enhanced vs original graph (on both evograph_non_pendant_no_stitch & evograph_routed)
        enh_vs_orig = {}
        for b in (5, 10):
            for m in ("evograph_non_pendant_no_stitch", "evograph_routed", "hipporag_ppr"):
                pb = paired_bootstrap_test(
                    res_enh["_per_b"][b][m]["recall"],
                    res_orig["_per_b"][b][m]["recall"],
                    n_boot=5000,
                    seed=42,
                )
                pb["p_formatted"] = "< 0.01" if pb["p_raw"] < 0.01 else f"{pb['p_raw']:.3f}"
                enh_vs_orig[f"B={b}_{m}"] = pb

        del res_orig["_per_b"], res_enh["_per_b"]
        out_ds[ds_name] = {
            "nodes": len(titles_orig),
            "enhanced_edge_breakdown": edge_src_counts,
            "original_graph": res_orig,
            "enhanced_graph": res_enh,
            "paired_bootstrap_enhanced_minus_original": enh_vs_orig,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }

    def _summarize_fails(flist: list[dict[str, Any]]) -> dict[str, Any]:
        cnts = Counter(f["bucket"] for f in flist)
        n = max(len(flist), 1)
        return {"total": len(flist), "counts": dict(cnts), "percentages": {k: round(v / n * 100.0, 1) for k, v in cnts.items()}}

    fb = _summarize_fails(failures_before)
    fa = _summarize_fails(failures_after)
    print(f"\n  Public 50-Failure Audit BEFORE (original title-mention graph): {fb['percentages']}", flush=True)
    print(f"  Public 50-Failure Audit AFTER  (entity co-mention + alias):    {fa['percentages']}", flush=True)

    return {
        "frozen_tau_seed": frozen_tau_seed,
        "datasets": out_ds,
        "public_50_failure_before": fb,
        "public_50_failure_after": fa,
    }


def main() -> None:
    for pvar in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ.pop(pvar, None)

    embedder = BatchedBGEEmbedder()
    frozen_tau, part1 = run_part_1_300paper_router(embedder)
    part2 = run_part_2_public_router_and_entity_edges(embedder, frozen_tau)

    out_path = Path("data/experiments/audit4_router_and_entity_edges_exact.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "part_1_query_regime_router_300paper": part1,
                "part_2_public_router_and_entity_edges": part2,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
