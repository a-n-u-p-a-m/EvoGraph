"""Command pattern for auditable, reversible agent mutations on the knowledge graph."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from evograph.graph.ontology import (
    EvolutionaryEdge,
    GraphNode,
    StructuralAnalysisResult,
)
from evograph.graph.repository import GraphRepository
from evograph.graph.uow import AbstractUnitOfWork


class GraphCommand(ABC):
    """Encapsulates a single reversible graph mutation."""

    @property
    @abstractmethod
    def description(self) -> str: ...

    @abstractmethod
    def execute(self, repo: GraphRepository) -> Any: ...

    @abstractmethod
    def undo(self, repo: GraphRepository) -> None: ...


class UpsertNodeCommand(GraphCommand):
    """Insert or update a node while recording prior state for exact rollback/undo."""

    def __init__(self, node: GraphNode) -> None:
        self._node = node.model_copy(deep=True)
        self._previous: GraphNode | None = None

    @property
    def description(self) -> str:
        return f"UpsertNode({self._node.id})"

    def execute(self, repo: GraphRepository) -> GraphNode:
        self._previous = repo.get_node(self._node.id)
        return repo.upsert_node(self._node)

    def undo(self, repo: GraphRepository) -> None:
        if self._previous is not None:
            repo.upsert_node(self._previous)
        else:
            repo.delete_node(self._node.id)


class DeleteNodeCommand(GraphCommand):
    """Delete a node and its incident edges while capturing both for exact undo restoration."""

    def __init__(self, node_id: str) -> None:
        self._node_id = node_id
        self._deleted_node: GraphNode | None = None
        self._deleted_edges: list[EvolutionaryEdge] = []

    @property
    def description(self) -> str:
        return f"DeleteNode({self._node_id})"

    def execute(self, repo: GraphRepository) -> GraphNode | None:
        self._deleted_node, self._deleted_edges = repo.delete_node(self._node_id)
        return self._deleted_node

    def undo(self, repo: GraphRepository) -> None:
        if self._deleted_node is not None:
            repo.upsert_node(self._deleted_node)
            for edge in self._deleted_edges:
                repo.upsert_edge(edge)


class UpsertEdgeCommand(GraphCommand):
    """Insert or update an evolutionary edge with full prior-state capture."""

    def __init__(self, edge: EvolutionaryEdge) -> None:
        self._edge = edge.model_copy(deep=True)
        self._previous: EvolutionaryEdge | None = None

    @property
    def description(self) -> str:
        return f"UpsertEdge({self._edge.id})"

    def execute(self, repo: GraphRepository) -> EvolutionaryEdge:
        self._previous = repo.get_edge(self._edge.id)
        return repo.upsert_edge(self._edge)

    def undo(self, repo: GraphRepository) -> None:
        if self._previous is not None:
            repo.upsert_edge(self._previous)
        else:
            repo.delete_edge(self._edge.id)


class DeleteEdgeCommand(GraphCommand):
    """Delete an evolutionary edge and restore it cleanly on undo."""

    def __init__(self, edge_id: str) -> None:
        self._edge_id = edge_id
        self._deleted_edge: EvolutionaryEdge | None = None

    @property
    def description(self) -> str:
        return f"DeleteEdge({self._edge_id})"

    def execute(self, repo: GraphRepository) -> EvolutionaryEdge | None:
        self._deleted_edge = repo.delete_edge(self._edge_id)
        return self._deleted_edge

    def undo(self, repo: GraphRepository) -> None:
        if self._deleted_edge is not None:
            repo.upsert_edge(self._deleted_edge)


class ApplyStructuralTagsCommand(GraphCommand):
    """Apply Tarjan articulation/bridge tags while keeping previous tags reversible."""

    def __init__(self, analysis: StructuralAnalysisResult) -> None:
        self._analysis = analysis.model_copy(deep=True)
        self._prev_articulations: set[str] = set()
        self._prev_bridges: set[str] = set()
        self._prev_cross_domain: set[str] = set()
        self._prev_components: dict[str, int] = {}

    @property
    def description(self) -> str:
        return (
            f"ApplyStructuralTags(articulations={len(self._analysis.articulation_node_ids)}, "
            f"bridges={len(self._analysis.bridge_edge_ids)})"
        )

    def execute(self, repo: GraphRepository) -> None:
        existing_nodes = repo.list_nodes()
        existing_edges = repo.list_edges()
        self._prev_articulations = {n.id for n in existing_nodes if n.is_articulation}
        self._prev_components = {
            n.id: n.component_id for n in existing_nodes if n.component_id is not None
        }
        self._prev_bridges = {e.id for e in existing_edges if e.is_bridge}
        self._prev_cross_domain = {e.id for e in existing_edges if e.is_cross_domain}

        repo.update_structural_tags(
            articulation_node_ids=self._analysis.articulation_node_ids,
            bridge_edge_ids=self._analysis.bridge_edge_ids,
            cross_domain_edge_ids=self._analysis.cross_domain_edge_ids,
            component_by_node=self._analysis.component_by_node,
        )

    def undo(self, repo: GraphRepository) -> None:
        repo.update_structural_tags(
            articulation_node_ids=self._prev_articulations,
            bridge_edge_ids=self._prev_bridges,
            cross_domain_edge_ids=self._prev_cross_domain,
            component_by_node=self._prev_components,
        )


class CommandManager:
    """Executes atomic command batches via a UnitOfWork with undo/redo history for HITL audits."""

    def __init__(self, uow_factory: Callable[[], AbstractUnitOfWork]) -> None:
        self._uow_factory = uow_factory
        self._undo_stack: list[list[GraphCommand]] = []
        self._redo_stack: list[list[GraphCommand]] = []

    @property
    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    @property
    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    def execute_batch(self, commands: list[GraphCommand]) -> list[Any]:
        """Execute a sequence of commands atomically; any error triggers UoW rollback."""
        if not commands:
            return []
        results: list[Any] = []
        with self._uow_factory() as uow:
            for cmd in commands:
                results.append(cmd.execute(uow.repo))
            uow.commit()
        self._undo_stack.append(list(commands))
        self._redo_stack.clear()
        return results

    def undo_last(self) -> list[str]:
        """Undo the most recent committed command batch in reverse order inside a new UoW."""
        if not self._undo_stack:
            return []
        batch = self._undo_stack.pop()
        with self._uow_factory() as uow:
            for cmd in reversed(batch):
                cmd.undo(uow.repo)
            uow.commit()
        self._redo_stack.append(batch)
        return [cmd.description for cmd in reversed(batch)]

    def redo_last(self) -> list[str]:
        """Re-apply the most recently undone command batch inside a new UoW."""
        if not self._redo_stack:
            return []
        batch = self._redo_stack.pop()
        with self._uow_factory() as uow:
            for cmd in batch:
                cmd.execute(uow.repo)
            uow.commit()
        self._undo_stack.append(batch)
        return [cmd.description for cmd in batch]
