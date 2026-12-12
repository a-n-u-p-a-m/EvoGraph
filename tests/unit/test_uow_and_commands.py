"""Layer 1 unit & Hypothesis tests for Unit of Work, reversible Commands, and Circuit Breaker."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evograph.graph.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerOpenError,
    CircuitState,
)
from evograph.graph.commands import (
    ApplyStructuralTagsCommand,
    CommandManager,
    DeleteEdgeCommand,
    DeleteNodeCommand,
    UpsertEdgeCommand,
    UpsertNodeCommand,
)
from evograph.graph.ontology import (
    Domain,
    EntityType,
    EvolutionaryEdge,
    GraphNode,
    RelationType,
)
from evograph.graph.repository import InMemoryGraphStore
from evograph.graph.tarjan import TarjanStructuralEngine
from evograph.graph.uow import InMemoryUnitOfWork


def _make_node(node_id: str, domain: Domain = Domain.CAUSAL_AI) -> GraphNode:
    return GraphNode(
        id=node_id,
        name=f"Entity {node_id}",
        entity_type=EntityType.METHOD,
        domain=domain,
    )


@pytest.mark.unit
@given(
    initial_ids=st.lists(st.text("abcdef", min_size=1, max_size=4), min_size=1, max_size=6),
    staged_ids=st.lists(st.text("ghijkl", min_size=1, max_size=4), min_size=1, max_size=6),
    failure_mode=st.sampled_from(["exception", "uncommitted", "explicit_rollback", "commit_fault"]),
)
@settings(max_examples=80, deadline=None)
def test_uow_rollback_preserves_committed_state_invariants(
    initial_ids: list[str],
    staged_ids: list[str],
    failure_mode: str,
) -> None:
    """Any aborted/failed UnitOfWork must leave committed store state 100% unchanged."""
    store = InMemoryGraphStore()
    with InMemoryUnitOfWork(store) as uow:
        for nid in set(initial_ids):
            uow.repo.upsert_node(_make_node(nid))
        uow.commit()

    before_nodes = set(store.nodes.keys())
    before_edges = set(store.edges.keys())

    if failure_mode == "exception":
        with pytest.raises(ValueError, match="mid-tx crash"), InMemoryUnitOfWork(store) as uow:
            for nid in set(staged_ids):
                uow.repo.upsert_node(_make_node(nid))
            raise ValueError("mid-tx crash")
    elif failure_mode == "uncommitted":
        with InMemoryUnitOfWork(store) as uow:
            for nid in set(staged_ids):
                uow.repo.upsert_node(_make_node(nid))
            # Exit without commit() -> automatic rollback
    elif failure_mode == "explicit_rollback":
        with InMemoryUnitOfWork(store) as uow:
            for nid in set(staged_ids):
                uow.repo.upsert_node(_make_node(nid))
            uow.rollback()
    else:
        with (
            pytest.raises(RuntimeError, match="Injected commit failure"),
            InMemoryUnitOfWork(store, fail_on_commit=True) as uow,
        ):
            for nid in set(staged_ids):
                uow.repo.upsert_node(_make_node(nid))
            uow.commit()

    assert set(store.nodes.keys()) == before_nodes
    assert set(store.edges.keys()) == before_edges


@pytest.mark.unit
def test_command_manager_atomic_batch_undo_and_redo() -> None:
    store = InMemoryGraphStore()
    manager = CommandManager(lambda: InMemoryUnitOfWork(store))

    n1 = _make_node("act_patch", Domain.MECHANISTIC_INTERPRETABILITY)
    n2 = _make_node("causal_abs", Domain.CAUSAL_AI)
    edge = EvolutionaryEdge(
        source_id="act_patch",
        target_id="causal_abs",
        relation_type=RelationType.BRIDGES_TO,
    )

    # Batch 1: insert two nodes + cross-domain bridge edge
    manager.execute_batch(
        [
            UpsertNodeCommand(n1),
            UpsertNodeCommand(n2),
            UpsertEdgeCommand(edge),
        ]
    )
    assert set(store.nodes.keys()) == {"act_patch", "causal_abs"}
    assert edge.id in store.edges
    assert store.edges[edge.id].is_cross_domain is True

    # Batch 2: apply Tarjan structural tags
    analysis = TarjanStructuralEngine().analyze(
        list(store.nodes.values()), list(store.edges.values())
    )
    manager.execute_batch([ApplyStructuralTagsCommand(analysis)])
    assert store.edges[edge.id].is_bridge is True

    # Batch 3: delete node (cascades incident edge), then undo restores both node & edge
    manager.execute_batch([DeleteNodeCommand("act_patch")])
    assert "act_patch" not in store.nodes
    assert edge.id not in store.edges

    undone = manager.undo_last()
    assert undone == ["DeleteNode(act_patch)"]
    assert "act_patch" in store.nodes
    assert edge.id in store.edges

    # Undo structural tags, then redo them
    manager.undo_last()
    assert store.edges[edge.id].is_bridge is False
    manager.redo_last()
    assert store.edges[edge.id].is_bridge is True

    # Delete edge & undo
    manager.execute_batch([DeleteEdgeCommand(edge.id)])
    assert edge.id not in store.edges
    manager.undo_last()
    assert edge.id in store.edges

    # Failing mid-batch command must roll back the entire batch atomically
    bad_edge = EvolutionaryEdge(
        source_id="act_patch",
        target_id="missing_node",
        relation_type=RelationType.EXTENDS_METHOD,
    )
    with pytest.raises(KeyError):
        manager.execute_batch(
            [
                UpsertNodeCommand(_make_node("orphan_temp")),
                UpsertEdgeCommand(bad_edge),
            ]
        )
    assert "orphan_temp" not in store.nodes


@pytest.mark.unit
@pytest.mark.asyncio
async def test_circuit_breaker_state_transitions_sync_and_async() -> None:
    now = [0.0]
    cb = CircuitBreaker(
        name="neo4j-write",
        failure_threshold=2,
        recovery_timeout_seconds=10.0,
        half_open_success_threshold=1,
        clock=lambda: now[0],
    )

    assert cb.state == CircuitState.CLOSED

    def flaky_fail() -> None:
        raise ConnectionError("db down")

    with pytest.raises(ConnectionError):
        cb.call(flaky_fail)
    assert cb.state == CircuitState.CLOSED
    assert cb.failure_count == 1

    # Second failure trips breaker OPEN
    with pytest.raises(ConnectionError):
        cb.call(flaky_fail)
    assert cb.state == CircuitState.OPEN

    # Calls while OPEN are immediately rejected
    with pytest.raises(CircuitBreakerOpenError):
        cb.call(lambda: "should not run")

    # Advance deterministic clock -> HALF_OPEN
    now[0] = 10.5
    assert cb.state == CircuitState.HALF_OPEN

    # Probe failure in HALF_OPEN re-opens immediately
    with pytest.raises(ConnectionError):
        cb.call(flaky_fail)
    assert cb.state == CircuitState.OPEN

    # Advance again -> HALF_OPEN, then async probe succeeds -> CLOSED
    now[0] = 21.0
    assert cb.state == CircuitState.HALF_OPEN

    async def healthy_async() -> str:
        return "recovered"

    assert await cb.call_async(healthy_async) == "recovered"
    assert cb.state == CircuitState.CLOSED
    assert cb.failure_count == 0
