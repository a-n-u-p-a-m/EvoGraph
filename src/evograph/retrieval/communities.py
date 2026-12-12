"""Personalized PageRank (PPR), Label-Propagation Communities, and Shortest-Path Explorer."""

from __future__ import annotations

from collections import Counter, defaultdict, deque

from pydantic import BaseModel, Field

from evograph.graph.ontology import Domain, EvolutionaryEdge, GraphNode


class CommunitySummary(BaseModel):
    """Thematic summary for a detected research community (Global GraphRAG search)."""

    community_id: int
    dominant_domain: Domain
    member_ids: list[str] = Field(default_factory=list)
    articulation_ids: list[str] = Field(default_factory=list)
    summary: str


class ShortestPathResult(BaseModel):
    """Directed/undirected lineage path connecting two concepts across domains."""

    source_id: str
    target_id: str
    found: bool
    hop_count: int = 0
    node_ids: list[str] = Field(default_factory=list)
    edges: list[EvolutionaryEdge] = Field(default_factory=list)


def compute_personalized_pagerank(
    seed_ids: list[str],
    nodes: list[GraphNode],
    edges: list[EvolutionaryEdge],
    *,
    alpha: float = 0.20,
    iterations: int = 20,
    bridge_weight: float = 1.6,
) -> dict[str, float]:
    """Bridge-weighted Personalized PageRank anchored on query seed entities."""
    if not nodes or not seed_ids:
        return {}
    node_ids = [n.id for n in nodes]
    valid_seeds = [s for s in seed_ids if s in set(node_ids)]
    if not valid_seeds:
        return {}

    adj: dict[str, list[tuple[str, float]]] = {nid: [] for nid in node_ids}
    for edge in edges:
        if edge.source_id in adj and edge.target_id in adj:
            w = bridge_weight if (edge.is_bridge or edge.is_cross_domain) else 1.0
            adj[edge.source_id].append((edge.target_id, w))
            adj[edge.target_id].append((edge.source_id, w))

    seed_mass = 1.0 / len(valid_seeds)
    personalization = {nid: (seed_mass if nid in valid_seeds else 0.0) for nid in node_ids}
    scores = dict(personalization)

    for _ in range(iterations):
        next_scores = {nid: alpha * personalization[nid] for nid in node_ids}
        for u, score_u in scores.items():
            neighbors = adj[u]
            if not neighbors:
                for s in valid_seeds:
                    next_scores[s] += (1.0 - alpha) * score_u * seed_mass
                continue
            total_w = sum(w for _, w in neighbors)
            for v, w in neighbors:
                next_scores[v] += (1.0 - alpha) * score_u * (w / total_w)
        scores = next_scores
    return scores


def detect_research_communities(
    nodes: list[GraphNode],
    edges: list[EvolutionaryEdge],
    *,
    max_iters: int = 15,
) -> list[CommunitySummary]:
    """Deterministic label-propagation community detection + natural-language summaries."""
    if not nodes:
        return []
    node_map = {n.id: n for n in nodes}
    adj: dict[str, list[tuple[str, float]]] = {n.id: [] for n in nodes}
    for edge in edges:
        if edge.source_id in adj and edge.target_id in adj:
            # Down-weight cross-domain bridges slightly so cohesive domain clusters emerge cleanly.
            w = 0.45 if edge.is_cross_domain else 1.0
            adj[edge.source_id].append((edge.target_id, w))
            adj[edge.target_id].append((edge.source_id, w))

    labels = {n.id: idx for idx, n in enumerate(sorted(nodes, key=lambda x: x.id))}
    ordered_ids = sorted(node_map.keys())

    for _ in range(max_iters):
        changed = False
        for nid in ordered_ids:
            neighbors = adj[nid]
            if not neighbors:
                continue
            votes: dict[int, float] = defaultdict(float)
            for nbr, weight in neighbors:
                votes[labels[nbr]] += weight
            best_label = min(
                votes.keys(),
                key=lambda lbl: (-votes[lbl], lbl),
            )
            if best_label != labels[nid]:
                labels[nid] = best_label
                changed = True
        if not changed:
            break

    groups: dict[int, list[GraphNode]] = defaultdict(list)
    for nid, lbl in labels.items():
        groups[lbl].append(node_map[nid])

    summaries: list[CommunitySummary] = []
    for comm_idx, members in enumerate(
        sorted(groups.values(), key=lambda grp: (-len(grp), min(m.id for m in grp)))
    ):
        domain_counts = Counter(m.domain for m in members)
        dominant_domain = domain_counts.most_common(1)[0][0]
        member_ids = sorted(m.id for m in members)
        artic_ids = sorted(m.id for m in members if m.is_articulation)
        names_preview = ", ".join(m.name for m in sorted(members, key=lambda x: x.name)[:5])
        artic_names = ", ".join(node_map[a].name for a in artic_ids)
        key_concepts = (
            f" Anchored by foundational articulation concepts: {artic_names}." if artic_ids else ""
        )
        summary_text = (
            f"Research cluster #{comm_idx + 1} ({dominant_domain.value.replace('_', ' ').title()}, "
            f"{len(members)} entities) encompasses {names_preview}.{key_concepts}"
        )
        summaries.append(
            CommunitySummary(
                community_id=comm_idx,
                dominant_domain=dominant_domain,
                member_ids=member_ids,
                articulation_ids=artic_ids,
                summary=summary_text,
            )
        )
    return summaries


def find_shortest_lineage_path(
    source_id: str,
    target_id: str,
    nodes: list[GraphNode],
    edges: list[EvolutionaryEdge],
    *,
    max_depth: int = 8,
) -> ShortestPathResult:
    """Find the shortest evolutionary path (undirected traversal preserving edge direction)."""
    node_ids = {n.id for n in nodes}
    if source_id not in node_ids or target_id not in node_ids:
        return ShortestPathResult(source_id=source_id, target_id=target_id, found=False)
    if source_id == target_id:
        return ShortestPathResult(
            source_id=source_id,
            target_id=target_id,
            found=True,
            hop_count=0,
            node_ids=[source_id],
            edges=[],
        )

    adj: dict[str, list[tuple[str, EvolutionaryEdge]]] = defaultdict(list)
    for edge in edges:
        adj[edge.source_id].append((edge.target_id, edge))
        adj[edge.target_id].append((edge.source_id, edge))

    visited = {source_id}
    queue: deque[tuple[str, list[str], list[EvolutionaryEdge]]] = deque(
        [(source_id, [source_id], [])]
    )
    while queue:
        curr, path_nodes, path_edges = queue.popleft()
        if len(path_edges) >= max_depth:
            continue
        for nxt, edge in adj.get(curr, []):
            if nxt == target_id:
                return ShortestPathResult(
                    source_id=source_id,
                    target_id=target_id,
                    found=True,
                    hop_count=len(path_edges) + 1,
                    node_ids=[*path_nodes, nxt],
                    edges=[*path_edges, edge],
                )
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, [*path_nodes, nxt], [*path_edges, edge]))

    return ShortestPathResult(source_id=source_id, target_id=target_id, found=False)
