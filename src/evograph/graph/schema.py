"""Neo4j 5.x Community-compatible schema constraints, property indexes, and native vector index."""

from __future__ import annotations

import re
from typing import Protocol

from evograph.config import Neo4jConfig

_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class CypherExecutable(Protocol):
    """Minimal protocol satisfied by Neo4j Session and Transaction objects."""

    def run(self, query: str, parameters: dict[str, object] | None = None) -> object: ...


def _validate_identifier(identifier: str) -> str:
    if not _SAFE_IDENTIFIER.match(identifier):
        raise ValueError(f"Unsafe Cypher identifier: {identifier!r}")
    return identifier


class Neo4jSchemaManager:
    """Provision idempotent Neo4j constraints, indexes, and native vector index."""

    def __init__(self, config: Neo4jConfig) -> None:
        self._config = config
        self._vector_index_name = _validate_identifier(config.vector_index_name)

    def build_ddl_statements(self) -> list[str]:
        """Return idempotent Cypher DDL statements compatible with Neo4j 5.24 Community."""
        dim = self._config.embedding_dim
        idx = self._vector_index_name
        return [
            (
                "CREATE CONSTRAINT evograph_entity_id_unique IF NOT EXISTS "
                "FOR (n:Entity) REQUIRE n.id IS UNIQUE"
            ),
            ("CREATE INDEX evograph_entity_domain_idx IF NOT EXISTS FOR (n:Entity) ON (n.domain)"),
            (
                "CREATE INDEX evograph_entity_type_idx IF NOT EXISTS "
                "FOR (n:Entity) ON (n.entity_type)"
            ),
            (
                "CREATE INDEX evograph_entity_articulation_idx IF NOT EXISTS "
                "FOR (n:Entity) ON (n.is_articulation)"
            ),
            (
                "CREATE INDEX evograph_entity_component_idx IF NOT EXISTS "
                "FOR (n:Entity) ON (n.component_id)"
            ),
            (
                "CREATE CONSTRAINT evograph_chunk_id_unique IF NOT EXISTS "
                "FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE"
            ),
            ("CREATE INDEX evograph_chunk_paper_idx IF NOT EXISTS FOR (c:Chunk) ON (c.paper_id)"),
            (
                f"CREATE VECTOR INDEX {idx} IF NOT EXISTS "
                "FOR (n:Entity) ON (n.embedding) "
                "OPTIONS {indexConfig: {"
                f"`vector.dimensions`: {dim}, "
                "`vector.similarity_function`: 'cosine'"
                "}}"
            ),
            (
                f"CREATE VECTOR INDEX {idx}_chunks IF NOT EXISTS "
                "FOR (c:Chunk) ON (c.embedding) "
                "OPTIONS {indexConfig: {"
                f"`vector.dimensions`: {dim}, "
                "`vector.similarity_function`: 'cosine'"
                "}}"
            ),
        ]

    def apply(self, session: CypherExecutable) -> int:
        """Execute all schema DDL statements idempotently and return the count applied."""
        statements = self.build_ddl_statements()
        for stmt in statements:
            session.run(stmt)
        return len(statements)
