"""Layer 1 property-based (Hypothesis) and structural tests for TarjanStructuralEngine."""

from __future__ import annotations

from collections import deque

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evograph.graph.ontology import (
    Domain,
    EntityType,
    EvolutionaryEdge,
    GraphNode,
    RelationType,
)
from evograph.graph.tarjan import TarjanStructuralEngine

_DOMAINS = [
    Domain.MECHANISTIC_INTERPRETABILITY,
    Domain.GRAPH_ML,
    Domain.CAUSAL_AI,
]
_RELATIONS = [
    RelationType.EXTENDS_METHOD,
    RelationType.REFUTES_CLAIM,
    RelationType.ADAPTS_THEORY_FROM,
    RelationType.BRIDGES_TO,
]


def _bfs_component_count(node_ids: set[str], edges: list[tuple[str, str]]) -> int:
    """Independent brute-force BFS oracle for connected component counting."""
    adj: dict[str, list[str]] = {nid: [] for nid in node_ids}
    for u, v in edges:
        if u in adj and v in adj:
            adj[u].append(v)
            adj[v].append(u)

    visited: set[str] = set()
    components = 0
    for start in node_ids:
        if start in visited:
            continue
        components += 1
        q: deque[str] = deque([start])
        visited.add(start)
        while q:
            curr = q.popleft()
            for nxt in adj[curr]:
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
    return components


@st.composite
def random_multigraph_strategy(
    draw: st.DrawFn,
    min_nodes: int = 0,
    max_nodes: int = 12,
    max_edges: int = 20,
) -> tuple[list[GraphNode], list[EvolutionaryEdge]]:
    """Hypothesis strategy generating arbitrary multi-domain typed multigraphs."""
    num_nodes = draw(st.integers(min_value=min_nodes, max_value=max_nodes))
    nodes = [
        GraphNode(
            id=f"n{i}",
            name=f"Node {i}",
            entity_type=EntityType.CONCEPT,
            domain=draw(st.sampled_from(_DOMAINS)),
        )
        for i in range(num_nodes)
    ]

    if num_nodes < 2:
        return nodes, []

    num_edges = draw(st.integers(min_value=0, max_value=max_edges))
    edges: list[EvolutionaryEdge] = []
    seen_ids: set[str] = set()

    for _ in range(num_edges):
        u = draw(st.integers(min_value=0, max_value=num_nodes - 1))
        v = draw(st.integers(min_value=0, max_value=num_nodes - 1))
        if u == v:
            continue
        rel = draw(st.sampled_from(_RELATIONS))
        edge = EvolutionaryEdge(
            source_id=f"n{u}",
            target_id=f"n{v}",
            relation_type=rel,
        )
        if edge.id not in seen_ids:
            seen_ids.add(edge.id)
            edges.append(edge)

    return nodes, edges


@pytest.mark.unit
@given(graph=random_multigraph_strategy())
@settings(max_examples=120, deadline=None)
def test_tarjan_bridge_and_articulation_invariants(
    graph: tuple[list[GraphNode], list[EvolutionaryEdge]],
) -> None:
    """Every detected bridge/articulation must match the exact brute-force cut definition."""
    nodes, edges = graph
    engine = TarjanStructuralEngine()
    result = engine.analyze(nodes, edges)

    node_ids = {n.id for n in nodes}
    edge_pairs = [(e.source_id, e.target_id) for e in edges]
    base_components = _bfs_component_count(node_ids, edge_pairs)
    assert result.component_count == base_components

    # 1. Exact bridge edge invariant (including parallel edges in multigraphs):
    #    edge e is a bridge iff removing e strictly increases connected component count.
    for idx, edge in enumerate(edges):
        remaining_pairs = edge_pairs[:idx] + edge_pairs[idx + 1 :]
        after_removal = _bfs_component_count(node_ids, remaining_pairs)
        is_true_bridge = after_removal > base_components
        assert (edge.id in result.bridge_edge_ids) == is_true_bridge

    # 2. Exact articulation node invariant:
    #    node u is an articulation point iff removing u strictly increases connected components
    #    of the remaining graph (counting u's own removal properly).
    for node in nodes:
        remaining_nodes = node_ids - {node.id}
        remaining_pairs = [(u, v) for u, v in edge_pairs if u != node.id and v != node.id]
        after_removal = _bfs_component_count(remaining_nodes, remaining_pairs)
        is_true_articulation = after_removal > base_components
        assert (node.id in result.articulation_node_ids) == is_true_articulation


@pytest.mark.unit
@given(
    base_graph=random_multigraph_strategy(min_nodes=2, max_nodes=12, max_edges=18),
    add_edge_specs=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=14),
            st.integers(min_value=0, max_value=14),
            st.sampled_from(_RELATIONS),
        ),
        max_size=6,
    ),
    delete_edge_indices=st.lists(st.integers(min_value=0, max_value=17), max_size=4),
    delete_node_indices=st.lists(st.integers(min_value=0, max_value=11), max_size=2),
)
@settings(max_examples=100, deadline=None)
def test_incremental_tarjan_exact_parity_with_full_recomputation(
    base_graph: tuple[list[GraphNode], list[EvolutionaryEdge]],
    add_edge_specs: list[tuple[int, int, RelationType]],
    delete_edge_indices: list[int],
    delete_node_indices: list[int],
) -> None:
    """Incremental recomputation must equal full recomputation across arbitrary graph edits."""
    nodes, edges = base_graph
    engine = TarjanStructuralEngine()
    previous = engine.analyze(nodes, edges)

    node_map = {n.id: n for n in nodes}
    edge_map = {e.id: e for e in edges}
    touched: set[str] = set()

    # Delete a subset of edges.
    existing_edge_ids = list(edge_map.keys())
    for idx in delete_edge_indices:
        if idx < len(existing_edge_ids):
            removed = edge_map.pop(existing_edge_ids[idx], None)
            if removed is not None:
                touched.add(removed.source_id)
                touched.add(removed.target_id)

    # Delete a subset of nodes (and incident edges).
    existing_node_ids = list(node_map.keys())
    for idx in delete_node_indices:
        if idx < len(existing_node_ids):
            nid = existing_node_ids[idx]
            if nid in node_map:
                del node_map[nid]
                touched.add(nid)
                for eid in [
                    k for k, e in edge_map.items() if e.source_id == nid or e.target_id == nid
                ]:
                    removed = edge_map.pop(eid)
                    touched.add(removed.source_id)
                    touched.add(removed.target_id)

    # Add new nodes/edges.
    for u_idx, v_idx, rel in add_edge_specs:
        if u_idx == v_idx:
            continue
        for idx in (u_idx, v_idx):
            nid = f"n{idx}"
            if nid not in node_map:
                node_map[nid] = GraphNode(
                    id=nid,
                    name=f"Node {idx}",
                    entity_type=EntityType.METHOD,
                    domain=_DOMAINS[idx % len(_DOMAINS)],
                )
                touched.add(nid)
        edge = EvolutionaryEdge(source_id=f"n{u_idx}", target_id=f"n{v_idx}", relation_type=rel)
        edge_map[edge.id] = edge
        touched.add(edge.source_id)
        touched.add(edge.target_id)

    new_nodes = list(node_map.values())
    new_edges = list(edge_map.values())

    incremental = engine.recompute_incremental(previous, new_nodes, new_edges, touched)
    full = engine.analyze(new_nodes, new_edges)

    assert incremental == full


@pytest.mark.unit
def test_figure_2_conceptual_multidomain_graph_bridges_and_articulation() -> None:
    """Validate Figure 2 from EvoGraph Spec: Causal Abstraction articulation & domain bridges."""
    nodes = [
        # Mechanistic Interpretability cluster
        GraphNode(
            id="circuits",
            name="Circuits (Olah et al.)",
            entity_type=EntityType.CONCEPT,
            domain=Domain.MECHANISTIC_INTERPRETABILITY,
        ),
        GraphNode(
            id="sae",
            name="Sparse Autoencoders",
            entity_type=EntityType.METHOD,
            domain=Domain.MECHANISTIC_INTERPRETABILITY,
        ),
        GraphNode(
            id="act_patch",
            name="Activation Patching",
            entity_type=EntityType.METHOD,
            domain=Domain.MECHANISTIC_INTERPRETABILITY,
        ),
        # Causal AI cluster (connected through Causal Abstraction)
        GraphNode(
            id="causal_abs",
            name="Causal Abstraction",
            entity_type=EntityType.THEORY,
            domain=Domain.CAUSAL_AI,
        ),
        GraphNode(
            id="do_calc",
            name="Do-Calculus & Backdoor Adj.",
            entity_type=EntityType.THEORY,
            domain=Domain.CAUSAL_AI,
        ),
        # GraphML cluster (branching out from Causal Abstraction)
        GraphNode(
            id="gnn_exp",
            name="GNN Explainer",
            entity_type=EntityType.METHOD,
            domain=Domain.GRAPH_ML,
        ),
        GraphNode(
            id="causal_gnn",
            name="Causal GNNs (CAL)",
            entity_type=EntityType.ARCHITECTURE,
            domain=Domain.GRAPH_ML,
        ),
    ]
    edges = [
        EvolutionaryEdge(
            source_id="sae", target_id="circuits", relation_type=RelationType.EXTENDS_METHOD
        ),
        EvolutionaryEdge(
            source_id="act_patch", target_id="circuits", relation_type=RelationType.EXTENDS_METHOD
        ),
        EvolutionaryEdge(
            source_id="act_patch", target_id="causal_abs", relation_type=RelationType.BRIDGES_TO
        ),
        EvolutionaryEdge(
            source_id="causal_abs",
            target_id="do_calc",
            relation_type=RelationType.ADAPTS_THEORY_FROM,
        ),
        EvolutionaryEdge(
            source_id="causal_gnn",
            target_id="causal_abs",
            relation_type=RelationType.ADAPTS_THEORY_FROM,
        ),
        EvolutionaryEdge(
            source_id="causal_gnn", target_id="gnn_exp", relation_type=RelationType.REFUTES_CLAIM
        ),
    ]

    result = TarjanStructuralEngine().analyze(nodes, edges)

    assert "causal_abs" in result.articulation_node_ids
    assert result.component_count == 1
    assert "act_patch::BRIDGES_TO::causal_abs" in result.bridge_edge_ids
    assert "act_patch::BRIDGES_TO::causal_abs" in result.cross_domain_edge_ids
    assert "causal_gnn::ADAPTS_THEORY_FROM::causal_abs" in result.cross_domain_edge_ids


@pytest.mark.unit
def test_tarjan_iterative_handles_deep_chains_without_recursion_error() -> None:
    """Iterative Tarjan must handle chains far deeper than Python's recursion limit."""
    length = 2500
    nodes = [
        GraphNode(
            id=f"p{i}",
            name=f"Paper {i}",
            entity_type=EntityType.PAPER,
            domain=Domain.MECHANISTIC_INTERPRETABILITY,
        )
        for i in range(length)
    ]
    edges = [
        EvolutionaryEdge(
            source_id=f"p{i + 1}",
            target_id=f"p{i}",
            relation_type=RelationType.EXTENDS_METHOD,
        )
        for i in range(length - 1)
    ]

    result = TarjanStructuralEngine().analyze(nodes, edges)

    assert result.component_count == 1
    assert len(result.bridge_edge_ids) == length - 1
    assert len(result.articulation_node_ids) == length - 2
    assert "p0" not in result.articulation_node_ids
    assert f"p{length - 1}" not in result.articulation_node_ids
