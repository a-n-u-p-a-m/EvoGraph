"""Layer 1 unit tests for EvoGraph typed ontology and Neo4j schema provisioning."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from evograph.config import Neo4jConfig
from evograph.graph.ontology import (
    Domain,
    EntityType,
    EvolutionaryEdge,
    GraphNode,
    RelationType,
    make_edge_id,
)
from evograph.graph.schema import Neo4jSchemaManager


class _FakeSession:
    def __init__(self) -> None:
        self.executed: list[str] = []

    def run(self, query: str, parameters: dict[str, object] | None = None) -> object:
        self.executed.append(query)
        return None


@pytest.mark.unit
def test_ontology_node_and_edge_validation() -> None:
    node = GraphNode(
        id="  causal_abstraction ",
        name=" Causal Abstraction ",
        entity_type=EntityType.THEORY,
        domain=Domain.CAUSAL_AI,
        year=2021,
        embedding=[0.1, 0.2, 0.3],
    )
    assert node.id == "causal_abstraction"
    assert node.name == "Causal Abstraction"

    edge = EvolutionaryEdge(
        source_id="activation_patching",
        target_id="causal_abstraction",
        relation_type=RelationType.ADAPTS_THEORY_FROM,
        confidence=0.92,
    )
    assert edge.id == make_edge_id(
        "activation_patching", RelationType.ADAPTS_THEORY_FROM, "causal_abstraction"
    )


@pytest.mark.unit
def test_ontology_rejects_self_loops_and_invalid_bounds() -> None:
    with pytest.raises(ValidationError, match="Self-loop"):
        EvolutionaryEdge(
            source_id="sae",
            target_id="sae",
            relation_type=RelationType.EXTENDS_METHOD,
        )

    with pytest.raises(ValidationError):
        EvolutionaryEdge(
            source_id="a",
            target_id="b",
            relation_type=RelationType.REFUTES_CLAIM,
            confidence=1.5,
        )

    with pytest.raises(ValidationError, match="empty"):
        GraphNode(
            id="x",
            name="X",
            entity_type=EntityType.METHOD,
            domain=Domain.GRAPH_ML,
            embedding=[],
        )


@pytest.mark.unit
def test_neo4j_schema_manager_generates_and_applies_idempotent_ddl() -> None:
    cfg = Neo4jConfig(vector_index_name="evograph_vec_idx", embedding_dim=768)
    manager = Neo4jSchemaManager(cfg)
    ddls = manager.build_ddl_statements()

    assert len(ddls) == 9
    assert all("IF NOT EXISTS" in stmt for stmt in ddls)
    assert any("REQUIRE n.id IS UNIQUE" in stmt for stmt in ddls)
    assert any("REQUIRE c.chunk_id IS UNIQUE" in stmt for stmt in ddls)
    assert any(
        "CREATE VECTOR INDEX evograph_vec_idx" in stmt
        and "`vector.dimensions`: 768" in stmt
        and "'cosine'" in stmt
        for stmt in ddls
    )
    assert any("CREATE VECTOR INDEX evograph_vec_idx_chunks" in stmt for stmt in ddls)

    session = _FakeSession()
    count = manager.apply(session)
    assert count == 9
    assert session.executed == ddls


@pytest.mark.unit
def test_neo4j_schema_manager_rejects_unsafe_index_identifier() -> None:
    cfg = Neo4jConfig(vector_index_name="bad; MATCH (n) DETACH DELETE n //")
    with pytest.raises(ValueError, match="Unsafe Cypher identifier"):
        Neo4jSchemaManager(cfg)
