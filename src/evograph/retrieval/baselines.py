"""Prior GraphRAG & IR Baselines for Fair Head-to-Head Evaluation.

Provides clean, zero-leakage in-repo replications of major retrieval paradigms on the
exact same knowledge graph and equal node/passage budget:
  - `BM25DenseRRFRetriever`: Sparse Okapi BM25 + Dense Cosine fused via RRF (no graph).
  - `HippoRAGStylePPRRetriever`: Uniform-weight Personalized PageRank over KG (no Tarjan
    bridge weighting, no articulation boost, no shortest-path stitching).
  - `LightRAGStyleDualRetriever`: Dual-level low-level (entity + 1-hop) + high-level
    (community summary) retrieval fused via RRF.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter

from evograph.graph.ontology import EvolutionaryEdge, GraphNode, RelationType
from evograph.graph.repository import GraphRepository
from evograph.ingestion.embeddings import (
    EmbeddingProvider,
    cosine_similarity,
    reciprocal_rank_fusion,
)
from evograph.retrieval.communities import (
    compute_personalized_pagerank,
    detect_research_communities,
)
from evograph.retrieval.retrievers import (
    GraphRetrieverStrategy,
    RetrievalResult,
    _build_undirected_adj,
    _filter_temporal_and_relations,
    _lexical_overlap,
    compute_relevance_abstention_score,
    serialize_subgraph,
)

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


def _bm25_scores(
    query_tokens: list[str],
    docs: list[tuple[str, list[str]]],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> dict[str, float]:
    """Compute standard Okapi BM25 scores over tokenized documents."""
    n_docs = len(docs)
    if n_docs == 0 or not query_tokens:
        return {doc_id: 0.0 for doc_id, _ in docs}

    df: Counter[str] = Counter()
    doc_tfs: dict[str, Counter[str]] = {}
    doc_lens: dict[str, int] = {}
    for doc_id, toks in docs:
        tf = Counter(toks)
        doc_tfs[doc_id] = tf
        doc_lens[doc_id] = len(toks)
        for t in tf:
            df[t] += 1

    avgdl = sum(doc_lens.values()) / max(n_docs, 1)
    q_unique = set(query_tokens)
    scores: dict[str, float] = {}
    for doc_id, _ in docs:
        tf = doc_tfs[doc_id]
        dl = doc_lens[doc_id]
        s = 0.0
        for qt in q_unique:
            f = tf.get(qt, 0)
            if f == 0:
                continue
            n_q = df.get(qt, 0)
            idf = math.log(1.0 + (n_docs - n_q + 0.5) / (n_q + 0.5))
            denom = f + k1 * (1.0 - b + b * dl / max(avgdl, 1e-6))
            s += idf * (f * (k1 + 1.0)) / max(denom, 1e-9)
        scores[doc_id] = s
    return scores


class BM25DenseRRFRetriever(GraphRetrieverStrategy):
    """Flat sparse BM25 + dense cosine RRF baseline (zero graph traversal)."""

    def __init__(self, *, rrf_k: int = 30) -> None:
        self._rrf_k = rrf_k

    @property
    def name(self) -> str:
        return "bm25_dense_rrf"

    def retrieve(
        self,
        query: str,
        repo: GraphRepository,
        embedder: EmbeddingProvider,
        *,
        top_k: int = 4,
        year_min: int | None = None,
        year_max: int | None = None,
        relation_types: list[RelationType] | None = None,
    ) -> RetrievalResult:
        start = time.perf_counter()
        all_nodes, _ = _filter_temporal_and_relations(
            repo.list_nodes(),
            repo.list_edges(),
            year_min=year_min,
            year_max=year_max,
            relation_types=relation_types,
        )
        if not all_nodes:
            return RetrievalResult(strategy_name=self.name)

        q_vec = embedder.embed(query)
        q_toks = _TOKEN_RE.findall(query.lower())
        docs = [(n.id, _TOKEN_RE.findall(f"{n.name} {n.description}".lower())) for n in all_nodes]
        bm25 = _bm25_scores(q_toks, docs)
        vec_ranked = sorted(
            all_nodes,
            key=lambda n: cosine_similarity(
                q_vec, n.embedding or embedder.embed(f"{n.name} {n.description}")
            ),
            reverse=True,
        )
        bm25_ranked = sorted(all_nodes, key=lambda n: bm25.get(n.id, 0.0), reverse=True)
        rrf = reciprocal_rank_fusion(
            [[n.id for n in vec_ranked], [n.id for n in bm25_ranked]], k=self._rrf_k
        )
        node_by_id = {n.id: n for n in all_nodes}
        ranked_ids = sorted(node_by_id.keys(), key=lambda nid: rrf.get(nid, 0.0), reverse=True)
        picked = [node_by_id[nid] for nid in ranked_ids[:top_k]]
        rel = compute_relevance_abstention_score(q_vec, set(q_toks), all_nodes, embedder)
        return RetrievalResult(
            strategy_name=self.name,
            seed_node_ids=[n.id for n in picked],
            nodes=picked,
            edges=[],
            max_relevance_score=rel,
            serialized_context=serialize_subgraph(picked, []),
            latency_ms=round((time.perf_counter() - start) * 1000.0, 3),
        )


class HippoRAGStylePPRRetriever(GraphRetrieverStrategy):
    """HippoRAG-style uniform Personalized PageRank over KG (no bridge weights or stitching)."""

    def __init__(self, *, alpha: float = 0.20, max_nodes: int = 22, rrf_k: int = 30) -> None:
        self._alpha = alpha
        self._max_nodes = max_nodes
        self._rrf_k = rrf_k

    @property
    def name(self) -> str:
        return "hipporag_ppr"

    def retrieve(
        self,
        query: str,
        repo: GraphRepository,
        embedder: EmbeddingProvider,
        *,
        top_k: int = 4,
        year_min: int | None = None,
        year_max: int | None = None,
        relation_types: list[RelationType] | None = None,
    ) -> RetrievalResult:
        start = time.perf_counter()
        all_nodes, all_edges = _filter_temporal_and_relations(
            repo.list_nodes(),
            repo.list_edges(),
            year_min=year_min,
            year_max=year_max,
            relation_types=relation_types,
        )
        if not all_nodes:
            return RetrievalResult(strategy_name=self.name)

        node_by_id = {n.id: n for n in all_nodes}
        q_vec = embedder.embed(query)
        q_toks = set(_TOKEN_RE.findall(query.lower()))

        vec_ranked = sorted(
            all_nodes,
            key=lambda n: cosine_similarity(
                q_vec, n.embedding or embedder.embed(f"{n.name} {n.description}")
            ),
            reverse=True,
        )
        lex_ranked = sorted(all_nodes, key=lambda n: _lexical_overlap(q_toks, n), reverse=True)
        rrf = reciprocal_rank_fusion(
            [[n.id for n in vec_ranked], [n.id for n in lex_ranked]], k=self._rrf_k
        )
        # Uniform seeds (NO articulation boost)
        seed_ids = sorted(node_by_id.keys(), key=lambda nid: rrf.get(nid, 0.0), reverse=True)[
            : min(top_k, 4)
        ]

        # Uniform-weight PPR (bridge_weight=1.0 -> pure HippoRAG PPR without Tarjan bridges)
        ppr = compute_personalized_pagerank(
            seed_ids, all_nodes, all_edges, alpha=self._alpha, bridge_weight=1.0
        )
        ranked_nodes = sorted(all_nodes, key=lambda n: ppr.get(n.id, 0.0), reverse=True)[
            : max(top_k, self._max_nodes)
        ]
        picked_ids = {n.id for n in ranked_nodes}
        picked_edges = [
            e for e in all_edges if e.source_id in picked_ids and e.target_id in picked_ids
        ]
        rel = compute_relevance_abstention_score(q_vec, q_toks, all_nodes, embedder)
        return RetrievalResult(
            strategy_name=self.name,
            seed_node_ids=seed_ids,
            nodes=ranked_nodes,
            edges=picked_edges,
            max_relevance_score=rel,
            serialized_context=serialize_subgraph(ranked_nodes, picked_edges),
            latency_ms=round((time.perf_counter() - start) * 1000.0, 3),
        )


class LightRAGStyleDualRetriever(GraphRetrieverStrategy):
    """LightRAG-style dual-level retrieval: low-level (entity + 1-hop) + high-level (community)."""

    def __init__(self, *, max_nodes: int = 22, rrf_k: int = 30) -> None:
        self._max_nodes = max_nodes
        self._rrf_k = rrf_k

    @property
    def name(self) -> str:
        return "lightrag_dual"

    def retrieve(
        self,
        query: str,
        repo: GraphRepository,
        embedder: EmbeddingProvider,
        *,
        top_k: int = 4,
        year_min: int | None = None,
        year_max: int | None = None,
        relation_types: list[RelationType] | None = None,
    ) -> RetrievalResult:
        start = time.perf_counter()
        all_nodes, all_edges = _filter_temporal_and_relations(
            repo.list_nodes(),
            repo.list_edges(),
            year_min=year_min,
            year_max=year_max,
            relation_types=relation_types,
        )
        if not all_nodes:
            return RetrievalResult(strategy_name=self.name)

        node_by_id = {n.id: n for n in all_nodes}
        adj = _build_undirected_adj(all_edges)
        q_vec = embedder.embed(query)
        q_toks = set(_TOKEN_RE.findall(query.lower()))

        # Low-level ranking: entity dense + lexical + 1-hop neighborhood
        low_scores: dict[str, float] = {}
        for n in all_nodes:
            cos = cosine_similarity(
                q_vec, n.embedding or embedder.embed(f"{n.name} {n.description}")
            )
            low_scores[n.id] = 0.65 * cos + 0.35 * _lexical_overlap(q_toks, n)
        low_seeds = sorted(node_by_id.keys(), key=lambda nid: low_scores[nid], reverse=True)[
            : min(top_k, 4)
        ]
        low_expanded: dict[str, float] = dict(low_scores)
        for sid in low_seeds:
            for nbr, _ in adj.get(sid, []):
                low_expanded[nbr] = max(low_expanded.get(nbr, 0.0), 0.75 * low_scores[sid])

        # High-level ranking: community-summary relevance
        communities = detect_research_communities(all_nodes, all_edges)
        comm_scores: dict[str, float] = {n.id: 0.0 for n in all_nodes}
        for comm in communities:
            c_cos = cosine_similarity(q_vec, embedder.embed(comm.summary))
            for mid in comm.member_ids:
                comm_scores[mid] = max(comm_scores.get(mid, 0.0), c_cos)

        low_rank = sorted(node_by_id.keys(), key=lambda nid: low_expanded[nid], reverse=True)
        high_rank = sorted(node_by_id.keys(), key=lambda nid: comm_scores[nid], reverse=True)
        fused = reciprocal_rank_fusion([low_rank, high_rank], k=self._rrf_k)

        ranked_nodes: list[GraphNode] = [
            node_by_id[nid]
            for nid in sorted(node_by_id.keys(), key=lambda x: fused.get(x, 0.0), reverse=True)[
                : max(top_k, self._max_nodes)
            ]
        ]
        picked_ids = {n.id for n in ranked_nodes}
        picked_edges: list[EvolutionaryEdge] = [
            e for e in all_edges if e.source_id in picked_ids and e.target_id in picked_ids
        ]
        rel = compute_relevance_abstention_score(q_vec, q_toks, all_nodes, embedder)
        return RetrievalResult(
            strategy_name=self.name,
            seed_node_ids=low_seeds,
            nodes=ranked_nodes,
            edges=picked_edges,
            community_summaries=[c.summary for c in communities[:3]],
            max_relevance_score=rel,
            serialized_context=serialize_subgraph(ranked_nodes, picked_edges),
            latency_ms=round((time.perf_counter() - start) * 1000.0, 3),
        )
