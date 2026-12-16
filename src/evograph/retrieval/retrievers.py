"""Dual-Level GraphRAG Retrievers: Vector-Only, Hybrid, k-Hop, Bridge-Aware (RRF + PPR + Chunks)."""

from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from collections import deque
from enum import StrEnum

from pydantic import BaseModel, Field

from evograph.graph.ontology import (
    EvolutionaryEdge,
    GraphNode,
    PaperChunk,
    QuantitativeClaim,
    RelationType,
)
from evograph.graph.repository import GraphRepository
from evograph.ingestion.embeddings import (
    CrossEncoderReranker,
    EmbeddingProvider,
    cosine_similarity,
    reciprocal_rank_fusion,
)
from evograph.retrieval.communities import (
    compute_personalized_pagerank,
    detect_research_communities,
)

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "from", "into", "over", "under", "that", "this",
        "what", "which", "does", "how", "why", "are", "was", "were", "can", "via",
        "using", "based", "toward", "towards", "about", "between", "through", "their",
    }
)


class QueryRegime(StrEnum):
    """Confident-seed query regime controlling retrieval traversal strategy."""

    MULTI_ENDPOINT = "multi_endpoint"  # >= 2 confident seeds -> PPR + shortest-path stitching
    SINGLE_ENDPOINT = "single_endpoint"  # == 1 confident seed -> 1-hop neighbor expansion
    EXPLORATORY = "exploratory"  # 0 confident seeds -> non-pendant PPR + BM25+Dense (no stitching)


def compute_seed_confidence(
    query_tokens: set[str],
    title: str,
    dense_cosine: float,
    *,
    lex_weight: float = 0.50,
) -> float:
    """Compute calibrated seed confidence from dense cosine and title token overlap."""
    base_title = re.sub(r"\s*\([^)]*\)$", "", title.lower()).strip()
    title_toks = [t for t in _TOKEN_RE.findall(base_title) if t not in _STOPWORDS]
    if not title_toks:
        title_cov = 0.0
    else:
        matched = sum(1 for t in title_toks if t in query_tokens)
        title_cov = matched / len(title_toks)
    cos_clamped = max(0.0, min(1.0, float(dense_cosine)))
    return round(lex_weight * title_cov + (1.0 - lex_weight) * cos_clamped, 4)


def classify_query_regime(
    candidate_confidences: list[tuple[str, float]],
    *,
    confidence_threshold: float = 0.65,
    candidate_titles: dict[str, str] | None = None,
) -> tuple[QueryRegime, list[str]]:
    """Classify query regime by counting distinct (non-subsumed) confident seed entities."""
    ranked = [
        (nid, conf)
        for nid, conf in sorted(candidate_confidences, key=lambda kv: kv[1], reverse=True)
        if conf >= confidence_threshold
    ]
    confident: list[str] = []
    accepted_token_sets: list[set[str]] = []
    for nid, _ in ranked:
        if candidate_titles is not None and nid in candidate_titles:
            base = re.sub(r"\s*\([^)]*\)$", "", candidate_titles[nid].lower()).strip()
            toks = {t for t in _TOKEN_RE.findall(base) if t not in _STOPWORDS}
            # Ignore a lower-ranked entity whose title tokens are a strict subset of an already
            # accepted confident seed (e.g. a concept name subsumed inside a full paper title).
            if toks and any(toks <= prev for prev in accepted_token_sets):
                continue
            accepted_token_sets.append(toks)
        confident.append(nid)
    if len(confident) >= 2:
        return QueryRegime.MULTI_ENDPOINT, confident
    if len(confident) == 1:
        return QueryRegime.SINGLE_ENDPOINT, confident
    return QueryRegime.EXPLORATORY, []


class RetrievalResult(BaseModel):
    """Structured dual-level subgraph + PDF chunk context returned by any retriever."""

    strategy_name: str
    seed_node_ids: list[str] = Field(default_factory=list)
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[EvolutionaryEdge] = Field(default_factory=list)
    chunks: list[PaperChunk] = Field(default_factory=list)
    claims: list[QuantitativeClaim] = Field(default_factory=list)
    community_summaries: list[str] = Field(default_factory=list)
    bridge_edge_ids: list[str] = Field(default_factory=list)
    articulation_node_ids: list[str] = Field(default_factory=list)
    max_relevance_score: float = 0.0
    cypher_used: str = ""
    serialized_context: str = ""
    latency_ms: float = 0.0


def build_bridge_aware_cypher(
    k_hop: int = 2,
    limit: int = 80,
    year_min: int | None = None,
    year_max: int | None = None,
) -> str:
    """Emit a strictly read-only parameterized Cypher query prioritizing bridges & articulations."""
    hops = max(1, min(int(k_hop), 4))
    cap = max(1, min(int(limit), 200))
    where_clauses = ["seed.id IN $seed_ids"]
    if year_min is not None:
        where_clauses.append(f"(neighbor.year IS NULL OR neighbor.year >= {int(year_min)})")
    if year_max is not None:
        where_clauses.append(f"(neighbor.year IS NULL OR neighbor.year <= {int(year_max)})")
    where_str = " AND ".join(where_clauses)
    return (
        f"MATCH path = (seed:Entity)-[rels*1..{hops}]-(neighbor:Entity)\n"
        f"WHERE {where_str}\n"
        "WITH neighbor, rels,\n"
        "     CASE WHEN neighbor.is_articulation THEN 1.5 ELSE 1.0 END AS node_boost\n"
        "RETURN neighbor.id AS id, neighbor.name AS name, neighbor.domain AS domain,\n"
        "       neighbor.is_articulation AS is_articulation, rels, node_boost\n"
        "ORDER BY node_boost DESC\n"
        f"LIMIT {cap}"
    )


_SERIALIZE_RELATION_PHRASES: dict[RelationType, str] = {
    RelationType.EXTENDS_METHOD: "builds directly upon",
    RelationType.REFUTES_CLAIM: "challenges and refutes",
    RelationType.ADAPTS_THEORY_FROM: "adapts formal theory from",
    RelationType.BRIDGES_TO: "forms an interdisciplinary bridge to",
    RelationType.USES_METHOD: "employs",
    RelationType.EVALUATES_ON: "evaluates on",
    RelationType.INTRODUCES: "introduces",
    RelationType.CITES: "references",
}


def serialize_subgraph(
    nodes: list[GraphNode],
    edges: list[EvolutionaryEdge],
    chunks: list[PaperChunk] | None = None,
    community_summaries: list[str] | None = None,
) -> str:
    """Serialize retrieved nodes, directional edges, and PDF chunk excerpts into LLM context."""
    node_names = {n.id: n.name for n in nodes}
    lines = ["=== Retrieved Research Entities ==="]
    for node in sorted(nodes, key=lambda n: n.id):
        tags = []
        if node.is_articulation:
            tags.append("ARTICULATION")
        if node.year:
            tags.append(str(node.year))
        tag_str = f" [{', '.join(tags)}]" if tags else ""
        lines.append(
            f"- {node.name} ({node.entity_type.value} | {node.domain.value})"
            f"{tag_str}: {node.description}"
        )

    if edges:
        lines.append("\n=== Directional Evolutionary Lineages ===")
        for edge in sorted(edges, key=lambda e: e.id):
            flags = []
            if edge.is_bridge:
                flags.append("structural bridge")
            if edge.is_cross_domain:
                flags.append("cross-domain")
            flag_str = f" ({', '.join(flags)})" if flags else ""
            src_label = node_names.get(edge.source_id, edge.source_id.replace("_", " ").title())
            tgt_label = node_names.get(edge.target_id, edge.target_id.replace("_", " ").title())
            rel_phrase = _SERIALIZE_RELATION_PHRASES.get(edge.relation_type, "relates to")
            lines.append(
                f"- {src_label} {rel_phrase} {tgt_label}"
                f"{flag_str}: {edge.evidence}"
            )

    if chunks:
        lines.append("\n=== Supporting Paper Passages (arXiv PDF Chunks) ===")
        for chunk in chunks[:6]:
            lines.append(
                f"- [{chunk.paper_title or chunk.paper_id}, p.{chunk.page_number}, "
                f"{chunk.section_heading}]: {chunk.text[:480]}"
            )

    if community_summaries:
        lines.append("\n=== Thematic Research Communities ===")
        for summary in community_summaries[:3]:
            lines.append(f"- {summary}")

    return "\n".join(lines)


def _lexical_overlap(query_tokens: set[str], node: GraphNode) -> float:
    if not query_tokens:
        return 0.0
    doc = f"{node.id.replace('_', ' ')} {node.name} {' '.join(node.aliases)} {node.description}"
    doc_tokens = set(_TOKEN_RE.findall(doc.lower()))
    if not doc_tokens:
        return 0.0
    hits = len(query_tokens & doc_tokens)
    name_tokens = set(_TOKEN_RE.findall(f"{node.name} {' '.join(node.aliases)}".lower()))
    name_hits = len(query_tokens & name_tokens)
    return (hits + 2.0 * name_hits) / (len(query_tokens) + 2.0)


def _filter_temporal_and_relations(
    nodes: list[GraphNode],
    edges: list[EvolutionaryEdge],
    *,
    year_min: int | None = None,
    year_max: int | None = None,
    relation_types: list[RelationType] | None = None,
) -> tuple[list[GraphNode], list[EvolutionaryEdge]]:
    filtered_nodes = [
        n
        for n in nodes
        if (year_min is None or n.year is None or n.year >= year_min)
        and (year_max is None or n.year is None or n.year <= year_max)
    ]
    valid_ids = {n.id for n in filtered_nodes}
    rel_set = set(relation_types) if relation_types else None
    filtered_edges = [
        e
        for e in edges
        if e.source_id in valid_ids
        and e.target_id in valid_ids
        and (rel_set is None or e.relation_type in rel_set)
    ]
    return filtered_nodes, filtered_edges


def _build_undirected_adj(
    edges: list[EvolutionaryEdge],
) -> dict[str, list[tuple[str, EvolutionaryEdge]]]:
    adj: dict[str, list[tuple[str, EvolutionaryEdge]]] = {}
    for edge in edges:
        adj.setdefault(edge.source_id, []).append((edge.target_id, edge))
        adj.setdefault(edge.target_id, []).append((edge.source_id, edge))
    return adj


def _shortest_path_edges(
    start_id: str,
    goal_id: str,
    adj: dict[str, list[tuple[str, EvolutionaryEdge]]],
    max_depth: int = 4,
) -> list[EvolutionaryEdge]:
    if start_id == goal_id:
        return []
    visited = {start_id}
    queue: deque[tuple[str, list[EvolutionaryEdge]]] = deque([(start_id, [])])
    while queue:
        curr, path = queue.popleft()
        if len(path) >= max_depth:
            continue
        for nxt, edge in adj.get(curr, []):
            if nxt == goal_id:
                return [*path, edge]
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, [*path, edge]))
    return []


def _rerank_chunks_for_query(
    query: str,
    chunks: list[PaperChunk],
    embedder: EmbeddingProvider,
    reranker: CrossEncoderReranker,
    *,
    max_chunks: int = 5,
) -> list[PaperChunk]:
    if not chunks:
        return []
    # Fast path when chunks already carry pre-computed embeddings in the active embedder space:
    # avoids N redundant HTTP /api/embeddings round-trips when CrossEncoder is not loaded.
    if not reranker.is_neural_active and all(
        c.embedding is not None and len(c.embedding) == embedder.dimension for c in chunks
    ):
        q_vec = embedder.embed(query)
        q_tokens = set(_TOKEN_RE.findall(query.lower()))
        fast_scores: list[float] = []
        for c in chunks:
            doc_text = f"{c.paper_title} {c.section_heading} {c.text}".lower()
            doc_tokens = set(_TOKEN_RE.findall(doc_text))
            overlap = len(q_tokens & doc_tokens) / max(len(q_tokens), 1)
            cos = max(0.0, cosine_similarity(q_vec, c.embedding or []))
            fast_scores.append(0.65 * cos + 0.35 * overlap)
        ranked = sorted(
            zip(fast_scores, chunks, strict=True), key=lambda pair: pair[0], reverse=True
        )
        return [chunk for _, chunk in ranked[:max_chunks]]

    scores = reranker.score_pairs(
        query,
        [f"{c.paper_title} {c.section_heading} {c.text}" for c in chunks],
        embedder=embedder,
    )
    ranked = sorted(zip(scores, chunks, strict=True), key=lambda pair: pair[0], reverse=True)
    return [chunk for _, chunk in ranked[:max_chunks]]


class GraphRetrieverStrategy(ABC):
    """Strategy interface enabling clean ablation across retrieval topologies."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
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
    ) -> RetrievalResult: ...


class VectorOnlyRetriever(GraphRetrieverStrategy):
    """Flat vector RAG baseline: top-k cosine similarity over node embeddings with zero edges."""

    @property
    def name(self) -> str:
        return "vector_only"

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
        query_vec = embedder.embed(query)
        nodes, _ = _filter_temporal_and_relations(
            repo.list_nodes(), [], year_min=year_min, year_max=year_max
        )

        # Prefer native Neo4j vector index when available and unfiltered
        native_hits = (
            repo.search_nodes_vector(query_vec, top_k=top_k)
            if year_min is None and year_max is None
            else []
        )
        if native_hits:
            scored = [(score, node) for node, score in native_hits]
        else:
            scored = [
                (
                    cosine_similarity(
                        query_vec, n.embedding or embedder.embed(f"{n.name} {n.description}")
                    ),
                    n,
                )
                for n in nodes
            ]
            scored.sort(key=lambda pair: pair[0], reverse=True)

        selected = [n for _, n in scored[:top_k]]
        max_rel = scored[0][0] if scored else 0.0
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return RetrievalResult(
            strategy_name=self.name,
            seed_node_ids=[n.id for n in selected],
            nodes=selected,
            edges=[],
            bridge_edge_ids=[],
            articulation_node_ids=[n.id for n in selected if n.is_articulation],
            max_relevance_score=round(max(0.0, max_rel), 4),
            cypher_used=(
                "CALL db.index.vector.queryNodes($index_name, $top_k, $embedding)\n"
                "YIELD node, score\n"
                "RETURN node.id AS id, score\n"
                f"LIMIT {top_k}"
            ),
            serialized_context=serialize_subgraph(selected, []),
            latency_ms=round(elapsed_ms, 3),
        )


class HybridRetriever(GraphRetrieverStrategy):
    """Hybrid dense vector + lexical keyword RRF scoring with induced edges among top-k nodes."""

    def __init__(self, *, vector_weight: float = 0.55, lexical_weight: float = 0.45) -> None:
        self._vector_weight = vector_weight
        self._lexical_weight = lexical_weight

    @property
    def name(self) -> str:
        return "hybrid"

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
        query_vec = embedder.embed(query)
        query_tokens = set(_TOKEN_RE.findall(query.lower()))
        nodes, all_edges = _filter_temporal_and_relations(
            repo.list_nodes(),
            repo.list_edges(),
            year_min=year_min,
            year_max=year_max,
            relation_types=relation_types,
        )

        scored: list[tuple[float, GraphNode]] = []
        for node in nodes:
            vec = node.embedding or embedder.embed(f"{node.name} {node.description}")
            vec_sim = cosine_similarity(query_vec, vec)
            lex_sim = _lexical_overlap(query_tokens, node)
            score = self._vector_weight * vec_sim + self._lexical_weight * lex_sim
            scored.append((score, node))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        selected = [n for _, n in scored[:top_k]]
        selected_ids = {n.id for n in selected}
        max_rel = scored[0][0] if scored else 0.0

        induced_edges = [
            e for e in all_edges if e.source_id in selected_ids and e.target_id in selected_ids
        ]
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return RetrievalResult(
            strategy_name=self.name,
            seed_node_ids=[n.id for n in selected],
            nodes=selected,
            edges=induced_edges,
            bridge_edge_ids=[e.id for e in induced_edges if e.is_bridge or e.is_cross_domain],
            articulation_node_ids=[n.id for n in selected if n.is_articulation],
            max_relevance_score=round(max(0.0, max_rel), 4),
            cypher_used=(
                "MATCH (a:Entity)-[r]->(b:Entity)\n"
                "WHERE a.id IN $seed_ids AND b.id IN $seed_ids\n"
                "RETURN a.id, type(r), b.id\n"
                "LIMIT 50"
            ),
            serialized_context=serialize_subgraph(selected, induced_edges),
            latency_ms=round(elapsed_ms, 3),
        )


class KHopSubgraphRetriever(GraphRetrieverStrategy):
    """k-Hop GraphRAG retriever expanding seed nodes via undirected BFS up to k hops."""

    def __init__(self, *, k_hop: int = 2, max_nodes: int = 18) -> None:
        self.k_hop = max(1, min(k_hop, 4))
        self._max_nodes = max_nodes

    @property
    def name(self) -> str:
        return f"k_hop_{self.k_hop}"

    def _select_seeds(
        self,
        query: str,
        nodes: list[GraphNode],
        embedder: EmbeddingProvider,
        top_k: int,
    ) -> tuple[list[GraphNode], float]:
        query_vec = embedder.embed(query)
        query_tokens = set(_TOKEN_RE.findall(query.lower()))
        scored = [
            (
                0.55
                * cosine_similarity(
                    query_vec, n.embedding or embedder.embed(f"{n.name} {n.description}")
                )
                + 0.45 * _lexical_overlap(query_tokens, n),
                n,
            )
            for n in nodes
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        max_rel = scored[0][0] if scored else 0.0
        return [n for _, n in scored[:top_k]], max_rel

    def retrieve(
        self,
        query: str,
        repo: GraphRepository,
        embedder: EmbeddingProvider,
        *,
        top_k: int = 3,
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
        node_by_id = {n.id: n for n in all_nodes}
        adj = _build_undirected_adj(all_edges)

        seeds, max_rel = self._select_seeds(query, all_nodes, embedder, top_k=top_k)
        seed_ids = [s.id for s in seeds]

        visited: set[str] = set(seed_ids)
        collected_edges: dict[str, EvolutionaryEdge] = {}
        queue: deque[tuple[str, int]] = deque((sid, 0) for sid in seed_ids)

        while queue and len(visited) < self._max_nodes:
            curr, depth = queue.popleft()
            if depth >= self.k_hop:
                continue
            for nxt, edge in adj.get(curr, []):
                collected_edges[edge.id] = edge
                if nxt not in visited and len(visited) < self._max_nodes:
                    visited.add(nxt)
                    queue.append((nxt, depth + 1))

        for edge in all_edges:
            if edge.source_id in visited and edge.target_id in visited:
                collected_edges[edge.id] = edge

        retrieved_nodes = [node_by_id[nid] for nid in visited if nid in node_by_id]
        retrieved_edges = list(collected_edges.values())
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return RetrievalResult(
            strategy_name=self.name,
            seed_node_ids=seed_ids,
            nodes=retrieved_nodes,
            edges=retrieved_edges,
            bridge_edge_ids=[e.id for e in retrieved_edges if e.is_bridge or e.is_cross_domain],
            articulation_node_ids=[n.id for n in retrieved_nodes if n.is_articulation],
            max_relevance_score=round(max(0.0, max_rel), 4),
            cypher_used=build_bridge_aware_cypher(
                k_hop=self.k_hop, limit=80, year_min=year_min, year_max=year_max
            ),
            serialized_context=serialize_subgraph(retrieved_nodes, retrieved_edges),
            latency_ms=round(elapsed_ms, 3),
        )


def compute_relevance_abstention_score(
    query_vec: list[float],
    query_tokens: set[str],
    all_nodes: list[GraphNode],
    embedder: EmbeddingProvider,
) -> float:
    """Canonical denoised relevance score used identically by production & calibration.

    Combines dense cosine similarity with lexical/alias overlap while guarding against
    high baseline dense-cosine floors (~0.45-0.60) on out-of-corpus queries.
    """
    if not all_nodes:
        return 0.0
    scored: list[tuple[float, float]] = []
    for n in all_nodes:
        cos = cosine_similarity(
            query_vec, n.embedding or embedder.embed(f"{n.name} {n.description}")
        )
        lex = _lexical_overlap(query_tokens, n)
        scored.append((cos, lex))
    best_lex = max((lex for _, lex in scored), default=0.0)
    best_cos = max((cos for cos, _ in scored), default=0.0)
    if best_lex < 0.08 and best_cos < 0.72:
        return round(max(0.0, best_lex * 0.65), 4)
    best_raw = max(
        (0.35 * max(0.0, cos - 0.15) + 0.65 * lex for cos, lex in scored),
        default=0.0,
    )
    return round(max(0.0, best_raw), 4)


class BridgeAwareGraphRAGRetriever(KHopSubgraphRetriever):
    """Dual-Level Bridge-Aware GraphRAG: RRF + Bridge-Weighted PPR + Chunk Reranking."""

    def __init__(
        self,
        *,
        k_hop: int = 2,
        bridge_boost_weight: float = 1.5,
        max_nodes: int = 22,
        ppr_alpha: float = 0.20,
        rrf_k: int = 30,
        articulation_boost: float = 1.15,
        use_ppr: bool = True,
        use_path_stitching: bool = True,
        use_reranker: bool = True,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        super().__init__(k_hop=k_hop, max_nodes=max_nodes)
        self._bridge_boost_weight = bridge_boost_weight
        self._ppr_alpha = ppr_alpha
        self._rrf_k = rrf_k
        self._articulation_boost = articulation_boost
        self._use_ppr = use_ppr
        self._use_path_stitching = use_path_stitching
        self._use_reranker = use_reranker
        self._reranker = reranker or CrossEncoderReranker()

    @property
    def name(self) -> str:
        return "bridge_aware"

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

        query_vec = embedder.embed(query)
        query_tokens = set(_TOKEN_RE.findall(query.lower()))

        # 1. Dual-ranking RRF seed fusion: Dense Vector ranking + Lexical/Alias ranking
        vec_ranked = sorted(
            all_nodes,
            key=lambda n: cosine_similarity(
                query_vec, n.embedding or embedder.embed(f"{n.name} {n.description}")
            ),
            reverse=True,
        )
        lex_ranked = sorted(
            all_nodes,
            key=lambda n: _lexical_overlap(query_tokens, n),
            reverse=True,
        )
        rrf_scores = reciprocal_rank_fusion(
            [[n.id for n in vec_ranked], [n.id for n in lex_ranked]], k=self._rrf_k
        )

        best_raw_rel = compute_relevance_abstention_score(
            query_vec, query_tokens, all_nodes, embedder
        )

        seed_ids = sorted(
            node_by_id.keys(),
            key=lambda nid: (
                rrf_scores.get(nid, 0.0)
                * (self._articulation_boost if node_by_id[nid].is_articulation else 1.0)
            ),
            reverse=True,
        )[:top_k]

        # 2. Bridge-weighted Personalized PageRank anchored on seeds
        ppr_scores = (
            compute_personalized_pagerank(
                seed_ids,
                all_nodes,
                all_edges,
                alpha=self._ppr_alpha,
                bridge_weight=self._bridge_boost_weight,
            )
            if self._use_ppr
            else {}
        )

        visited: set[str] = set(seed_ids)
        collected_edges: dict[str, EvolutionaryEdge] = {}

        # 3. Stitch shortest connecting paths between top seeds (cross-domain bridge chains)
        if self._use_path_stitching:
            for i in range(len(seed_ids)):
                for j in range(i + 1, len(seed_ids)):
                    for edge in _shortest_path_edges(seed_ids[i], seed_ids[j], adj, max_depth=4):
                        collected_edges[edge.id] = edge
                        visited.add(edge.source_id)
                        visited.add(edge.target_id)

        # 4. Bridge + PPR prioritized k-hop expansion
        queue: deque[tuple[str, int]] = deque((sid, 0) for sid in seed_ids)
        while queue and len(visited) < self._max_nodes:
            curr, depth = queue.popleft()
            if depth >= self.k_hop:
                continue
            neighbors = sorted(
                adj.get(curr, []),
                key=lambda item: (
                    (
                        self._bridge_boost_weight
                        if (item[1].is_bridge or item[1].is_cross_domain)
                        else 1.0
                    )
                    * (1.0 + 3.0 * ppr_scores.get(item[0], 0.0))
                ),
                reverse=True,
            )
            for nxt, edge in neighbors:
                if nxt not in visited and len(visited) >= self._max_nodes:
                    continue
                collected_edges[edge.id] = edge
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, depth + 1))

        for edge in all_edges:
            if edge.source_id in visited and edge.target_id in visited:
                collected_edges[edge.id] = edge

        # Order retrieved nodes by PPR + RRF importance
        retrieved_nodes = sorted(
            [node_by_id[nid] for nid in visited if nid in node_by_id],
            key=lambda n: ppr_scores.get(n.id, 0.0) + rrf_scores.get(n.id, 0.0),
            reverse=True,
        )
        retrieved_edges = sorted(
            collected_edges.values(),
            key=lambda e: (e.is_cross_domain, e.is_bridge, e.confidence),
            reverse=True,
        )

        # 5. Dual-Level Evidence: pull & cross-encoder rerank supporting PDF chunks + claims
        retrieved_ids = [n.id for n in retrieved_nodes]
        raw_chunks = repo.list_chunks(entity_ids=retrieved_ids)
        ranked_chunks = (
            _rerank_chunks_for_query(query, raw_chunks, embedder, self._reranker, max_chunks=5)
            if self._use_reranker
            else raw_chunks[:5]
        )
        matched_claims = [c for c in repo.list_claims() if c.entity_id in set(retrieved_ids)][:6]

        # 6. Community context for global/thematic queries
        global_cues = {"overview", "themes", "debates", "landscape", "major", "summary", "clusters"}
        community_texts: list[str] = []
        if query_tokens & global_cues:
            comms = detect_research_communities(all_nodes, all_edges)
            community_texts = [c.summary for c in comms[:3]]

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return RetrievalResult(
            strategy_name=self.name,
            seed_node_ids=seed_ids,
            nodes=retrieved_nodes,
            edges=retrieved_edges,
            chunks=ranked_chunks,
            claims=matched_claims,
            community_summaries=community_texts,
            bridge_edge_ids=[e.id for e in retrieved_edges if e.is_bridge or e.is_cross_domain],
            articulation_node_ids=[n.id for n in retrieved_nodes if n.is_articulation],
            max_relevance_score=round(max(0.0, best_raw_rel), 4),
            cypher_used=build_bridge_aware_cypher(
                k_hop=self.k_hop, limit=100, year_min=year_min, year_max=year_max
            ),
            serialized_context=serialize_subgraph(
                retrieved_nodes, retrieved_edges, ranked_chunks, community_texts
            ),
            latency_ms=round(elapsed_ms, 3),
        )


def build_retriever(
    strategy_name: str,
    *,
    k_hop: int = 2,
    bridge_boost_weight: float = 1.5,
) -> GraphRetrieverStrategy:
    """Factory returning the requested Strategy implementation by name."""
    key = strategy_name.strip().lower()
    if key == "vector_only":
        return VectorOnlyRetriever()
    if key == "hybrid":
        return HybridRetriever()
    if key == "k_hop":
        return KHopSubgraphRetriever(k_hop=k_hop)
    if key == "bridge_aware":
        return BridgeAwareGraphRAGRetriever(
            k_hop=k_hop,
            bridge_boost_weight=bridge_boost_weight,
        )
    raise ValueError(f"Unknown retrieval strategy: {strategy_name!r}")
