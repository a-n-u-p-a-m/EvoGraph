"""Repository abstraction for EvoGraph knowledge graph persistence (Neo4j + In-Memory)."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from typing import Any

from evograph.graph.ontology import (
    Domain,
    EntityType,
    EvolutionaryEdge,
    GraphNode,
    PaperChunk,
    QuantitativeClaim,
    RelationType,
)


class GraphRepository(ABC):
    """Abstract repository encapsulating typed node/edge persistence and structural tags."""

    @abstractmethod
    def upsert_node(self, node: GraphNode) -> GraphNode: ...

    @abstractmethod
    def get_node(self, node_id: str) -> GraphNode | None: ...

    @abstractmethod
    def delete_node(self, node_id: str) -> tuple[GraphNode | None, list[EvolutionaryEdge]]:
        """Delete a node and its incident edges, returning both for command reversibility."""

    @abstractmethod
    def upsert_edge(self, edge: EvolutionaryEdge) -> EvolutionaryEdge: ...

    @abstractmethod
    def get_edge(self, edge_id: str) -> EvolutionaryEdge | None: ...

    @abstractmethod
    def delete_edge(self, edge_id: str) -> EvolutionaryEdge | None: ...

    @abstractmethod
    def list_nodes(self, domain: Domain | None = None) -> list[GraphNode]: ...

    @abstractmethod
    def list_edges(self, relation_type: RelationType | None = None) -> list[EvolutionaryEdge]: ...

    @abstractmethod
    def update_structural_tags(
        self,
        articulation_node_ids: set[str],
        bridge_edge_ids: set[str],
        cross_domain_edge_ids: set[str],
        component_by_node: dict[str, int],
    ) -> None: ...

    def upsert_chunk(self, chunk: PaperChunk) -> PaperChunk:
        """Persist a section-aware PDF chunk linked to canonical entities."""
        return chunk

    def list_chunks(self, entity_ids: list[str] | None = None) -> list[PaperChunk]:
        """List PDF chunks, optionally filtered to those linked to `entity_ids`."""
        return []

    def upsert_claim(self, claim: QuantitativeClaim) -> QuantitativeClaim:
        """Persist a quantitative empirical claim linked to an entity."""
        return claim

    def list_claims(self, entity_ids: list[str] | None = None) -> list[QuantitativeClaim]:
        """List quantitative claims, optionally filtered by entity IDs."""
        return []

    def search_nodes_vector(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        index_name: str = "evograph_entity_embeddings",
    ) -> list[tuple[GraphNode, float]]:
        """Execute vector similarity search (native Neo4j index when available)."""
        return []


class InMemoryGraphStore:
    """Thread-local/test backing store holding committed graph state across UoW boundaries."""

    def __init__(self) -> None:
        self.nodes: dict[str, GraphNode] = {}
        self.edges: dict[str, EvolutionaryEdge] = {}
        self.chunks: dict[str, PaperChunk] = {}
        self.claims: dict[str, QuantitativeClaim] = {}


class InMemoryGraphRepository(GraphRepository):
    """Transactional in-memory GraphRepository used by Layer 1 unit and property-based tests."""

    def __init__(
        self,
        nodes: dict[str, GraphNode] | None = None,
        edges: dict[str, EvolutionaryEdge] | None = None,
        chunks: dict[str, PaperChunk] | None = None,
        claims: dict[str, QuantitativeClaim] | None = None,
    ) -> None:
        self._nodes: dict[str, GraphNode] = (
            {k: v.model_copy(deep=True) for k, v in nodes.items()} if nodes else {}
        )
        self._edges: dict[str, EvolutionaryEdge] = (
            {k: v.model_copy(deep=True) for k, v in edges.items()} if edges else {}
        )
        self._chunks: dict[str, PaperChunk] = (
            {k: v.model_copy(deep=True) for k, v in chunks.items()} if chunks else {}
        )
        self._claims: dict[str, QuantitativeClaim] = (
            {k: v.model_copy(deep=True) for k, v in claims.items()} if claims else {}
        )

    def snapshot(
        self,
    ) -> tuple[
        dict[str, GraphNode],
        dict[str, EvolutionaryEdge],
        dict[str, PaperChunk],
        dict[str, QuantitativeClaim],
    ]:
        return (
            {k: v.model_copy(deep=True) for k, v in self._nodes.items()},
            {k: v.model_copy(deep=True) for k, v in self._edges.items()},
            {k: v.model_copy(deep=True) for k, v in self._chunks.items()},
            {k: v.model_copy(deep=True) for k, v in self._claims.items()},
        )

    def upsert_node(self, node: GraphNode) -> GraphNode:
        stored = node.model_copy(deep=True)
        stored.updated_at = datetime.now(UTC)
        self._nodes[stored.id] = stored
        return stored.model_copy(deep=True)

    def get_node(self, node_id: str) -> GraphNode | None:
        node = self._nodes.get(node_id)
        return node.model_copy(deep=True) if node else None

    def delete_node(self, node_id: str) -> tuple[GraphNode | None, list[EvolutionaryEdge]]:
        removed_node = self._nodes.pop(node_id, None)
        if removed_node is None:
            return None, []
        incident_ids = [
            eid
            for eid, edge in self._edges.items()
            if edge.source_id == node_id or edge.target_id == node_id
        ]
        removed_edges = [self._edges.pop(eid).model_copy(deep=True) for eid in incident_ids]
        return removed_node.model_copy(deep=True), removed_edges

    def upsert_edge(self, edge: EvolutionaryEdge) -> EvolutionaryEdge:
        if edge.source_id not in self._nodes or edge.target_id not in self._nodes:
            raise KeyError(
                f"Cannot create edge {edge.id!r}: both endpoints "
                f"({edge.source_id!r}, {edge.target_id!r}) must exist."
            )
        stored = edge.model_copy(deep=True)
        src_domain = self._nodes[stored.source_id].domain
        tgt_domain = self._nodes[stored.target_id].domain
        stored.is_cross_domain = src_domain != tgt_domain
        self._edges[stored.id] = stored
        return stored.model_copy(deep=True)

    def get_edge(self, edge_id: str) -> EvolutionaryEdge | None:
        edge = self._edges.get(edge_id)
        return edge.model_copy(deep=True) if edge else None

    def delete_edge(self, edge_id: str) -> EvolutionaryEdge | None:
        removed = self._edges.pop(edge_id, None)
        return removed.model_copy(deep=True) if removed else None

    def list_nodes(self, domain: Domain | None = None) -> list[GraphNode]:
        nodes = list(self._nodes.values())
        if domain is not None:
            nodes = [n for n in nodes if n.domain == domain]
        return [n.model_copy(deep=True) for n in nodes]

    def list_edges(self, relation_type: RelationType | None = None) -> list[EvolutionaryEdge]:
        edges = list(self._edges.values())
        if relation_type is not None:
            edges = [e for e in edges if e.relation_type == relation_type]
        return [e.model_copy(deep=True) for e in edges]

    def update_structural_tags(
        self,
        articulation_node_ids: set[str],
        bridge_edge_ids: set[str],
        cross_domain_edge_ids: set[str],
        component_by_node: dict[str, int],
    ) -> None:
        for node_id, node in self._nodes.items():
            node.is_articulation = node_id in articulation_node_ids
            node.component_id = component_by_node.get(node_id)
        for edge_id, edge in self._edges.items():
            edge.is_bridge = edge_id in bridge_edge_ids
            edge.is_cross_domain = edge_id in cross_domain_edge_ids

    def upsert_chunk(self, chunk: PaperChunk) -> PaperChunk:
        stored = chunk.model_copy(deep=True)
        self._chunks[stored.chunk_id] = stored
        return stored.model_copy(deep=True)

    def list_chunks(self, entity_ids: list[str] | None = None) -> list[PaperChunk]:
        chunks = list(self._chunks.values())
        if entity_ids is not None:
            wanted = set(entity_ids)
            chunks = [c for c in chunks if wanted.intersection(c.entity_ids)]
        return [c.model_copy(deep=True) for c in chunks]

    def upsert_claim(self, claim: QuantitativeClaim) -> QuantitativeClaim:
        stored = claim.model_copy(deep=True)
        self._claims[stored.claim_id] = stored
        return stored.model_copy(deep=True)

    def list_claims(self, entity_ids: list[str] | None = None) -> list[QuantitativeClaim]:
        claims = list(self._claims.values())
        if entity_ids is not None:
            wanted = set(entity_ids)
            claims = [c for c in claims if c.entity_id in wanted]
        return [c.model_copy(deep=True) for c in claims]


class Neo4jGraphRepository(GraphRepository):
    """Parameterized Neo4j repository executing inside an explicit Neo4j transaction."""

    def __init__(self, tx: Any) -> None:
        self._tx = tx

    @staticmethod
    def _node_from_record(props: dict[str, Any]) -> GraphNode:
        metadata_raw = props.get("metadata_json") or "{}"
        return GraphNode(
            id=props["id"],
            name=props["name"],
            entity_type=EntityType(props["entity_type"]),
            domain=Domain(props["domain"]),
            description=props.get("description", ""),
            year=props.get("year"),
            source_papers=list(props.get("source_papers") or []),
            aliases=list(props.get("aliases") or []),
            embedding=list(props["embedding"]) if props.get("embedding") is not None else None,
            is_articulation=bool(props.get("is_articulation", False)),
            component_id=props.get("component_id"),
            metadata=json.loads(metadata_raw),
        )

    @staticmethod
    def _edge_from_record(
        props: dict[str, Any],
        source_id: str,
        target_id: str,
        rel_type: str,
    ) -> EvolutionaryEdge:
        metadata_raw = props.get("metadata_json") or "{}"
        return EvolutionaryEdge(
            id=props["id"],
            source_id=source_id,
            target_id=target_id,
            relation_type=RelationType(rel_type),
            confidence=float(props.get("confidence", 1.0)),
            evidence=props.get("evidence", ""),
            source_paper=props.get("source_paper", ""),
            is_bridge=bool(props.get("is_bridge", False)),
            is_cross_domain=bool(props.get("is_cross_domain", False)),
            metadata=json.loads(metadata_raw),
        )

    def upsert_node(self, node: GraphNode) -> GraphNode:
        query = """
        MERGE (n:Entity {id: $id})
        SET n.name = $name,
            n.entity_type = $entity_type,
            n.domain = $domain,
            n.description = $description,
            n.year = $year,
            n.source_papers = $source_papers,
            n.aliases = $aliases,
            n.embedding = $embedding,
            n.is_articulation = $is_articulation,
            n.component_id = $component_id,
            n.metadata_json = $metadata_json,
            n.updated_at = $updated_at
        RETURN properties(n) AS props
        """
        now_iso = datetime.now(UTC).isoformat()
        result = self._tx.run(
            query,
            {
                "id": node.id,
                "name": node.name,
                "entity_type": node.entity_type.value,
                "domain": node.domain.value,
                "description": node.description,
                "year": node.year,
                "source_papers": node.source_papers,
                "aliases": node.aliases,
                "embedding": node.embedding,
                "is_articulation": node.is_articulation,
                "component_id": node.component_id,
                "metadata_json": json.dumps(node.metadata),
                "updated_at": now_iso,
            },
        )
        record = result.single()
        return self._node_from_record(record["props"])

    def get_node(self, node_id: str) -> GraphNode | None:
        result = self._tx.run(
            "MATCH (n:Entity {id: $id}) RETURN properties(n) AS props",
            {"id": node_id},
        )
        record = result.single()
        return self._node_from_record(record["props"]) if record else None

    def delete_node(self, node_id: str) -> tuple[GraphNode | None, list[EvolutionaryEdge]]:
        existing = self.get_node(node_id)
        if existing is None:
            return None, []
        inc_result = self._tx.run(
            """
            MATCH (a:Entity)-[r]->(b:Entity)
            WHERE a.id = $id OR b.id = $id
            RETURN properties(r) AS props, a.id AS src, b.id AS tgt, type(r) AS rel_type
            """,
            {"id": node_id},
        )
        incident = [
            self._edge_from_record(rec["props"], rec["src"], rec["tgt"], rec["rel_type"])
            for rec in inc_result
        ]
        self._tx.run("MATCH (n:Entity {id: $id}) DETACH DELETE n", {"id": node_id})
        return existing, incident

    def upsert_edge(self, edge: EvolutionaryEdge) -> EvolutionaryEdge:
        # Strict enum whitelist ensures relationship label interpolation is injection-safe.
        rel_label = RelationType(edge.relation_type).value
        query = f"""
        MATCH (s:Entity {{id: $source_id}}), (t:Entity {{id: $target_id}})
        MERGE (s)-[r:{rel_label} {{id: $id}}]->(t)
        SET r.confidence = $confidence,
            r.evidence = $evidence,
            r.source_paper = $source_paper,
            r.is_bridge = $is_bridge,
            r.is_cross_domain = (s.domain <> t.domain),
            r.metadata_json = $metadata_json
        RETURN properties(r) AS props, s.id AS src, t.id AS tgt, type(r) AS rel_type
        """
        result = self._tx.run(
            query,
            {
                "id": edge.id,
                "source_id": edge.source_id,
                "target_id": edge.target_id,
                "confidence": edge.confidence,
                "evidence": edge.evidence,
                "source_paper": edge.source_paper,
                "is_bridge": edge.is_bridge,
                "metadata_json": json.dumps(edge.metadata),
            },
        )
        record = result.single()
        if record is None:
            raise KeyError(
                f"Cannot create edge {edge.id!r}: endpoints "
                f"({edge.source_id!r}, {edge.target_id!r}) not found."
            )
        return self._edge_from_record(
            record["props"], record["src"], record["tgt"], record["rel_type"]
        )

    def get_edge(self, edge_id: str) -> EvolutionaryEdge | None:
        result = self._tx.run(
            """
            MATCH (s:Entity)-[r {id: $id}]->(t:Entity)
            RETURN properties(r) AS props, s.id AS src, t.id AS tgt, type(r) AS rel_type
            """,
            {"id": edge_id},
        )
        record = result.single()
        if record is None:
            return None
        return self._edge_from_record(
            record["props"], record["src"], record["tgt"], record["rel_type"]
        )

    def delete_edge(self, edge_id: str) -> EvolutionaryEdge | None:
        existing = self.get_edge(edge_id)
        if existing is None:
            return None
        self._tx.run("MATCH (:Entity)-[r {id: $id}]->(:Entity) DELETE r", {"id": edge_id})
        return existing

    def list_nodes(self, domain: Domain | None = None) -> list[GraphNode]:
        if domain is None:
            result = self._tx.run("MATCH (n:Entity) RETURN properties(n) AS props")
        else:
            result = self._tx.run(
                "MATCH (n:Entity {domain: $domain}) RETURN properties(n) AS props",
                {"domain": domain.value},
            )
        return [self._node_from_record(rec["props"]) for rec in result]

    def list_edges(self, relation_type: RelationType | None = None) -> list[EvolutionaryEdge]:
        if relation_type is None:
            result = self._tx.run(
                """
                MATCH (s:Entity)-[r]->(t:Entity)
                RETURN properties(r) AS props, s.id AS src, t.id AS tgt, type(r) AS rel_type
                """
            )
        else:
            rel_label = RelationType(relation_type).value
            result = self._tx.run(
                f"""
                MATCH (s:Entity)-[r:{rel_label}]->(t:Entity)
                RETURN properties(r) AS props, s.id AS src, t.id AS tgt, type(r) AS rel_type
                """
            )
        return [
            self._edge_from_record(rec["props"], rec["src"], rec["tgt"], rec["rel_type"])
            for rec in result
        ]

    def update_structural_tags(
        self,
        articulation_node_ids: set[str],
        bridge_edge_ids: set[str],
        cross_domain_edge_ids: set[str],
        component_by_node: dict[str, int],
    ) -> None:
        node_updates = [
            {
                "id": nid,
                "is_articulation": nid in articulation_node_ids,
                "component_id": comp_id,
            }
            for nid, comp_id in component_by_node.items()
        ]
        if node_updates:
            self._tx.run(
                """
                UNWIND $updates AS row
                MATCH (n:Entity {id: row.id})
                SET n.is_articulation = row.is_articulation,
                    n.component_id = row.component_id
                """,
                {"updates": node_updates},
            )
        self._tx.run(
            """
            MATCH (:Entity)-[r]->(:Entity)
            SET r.is_bridge = (r.id IN $bridge_ids),
                r.is_cross_domain = (r.id IN $cross_domain_ids)
            """,
            {
                "bridge_ids": list(bridge_edge_ids),
                "cross_domain_ids": list(cross_domain_edge_ids),
            },
        )

    def upsert_chunk(self, chunk: PaperChunk) -> PaperChunk:
        self._tx.run(
            """
            MERGE (c:Chunk {chunk_id: $chunk_id})
            SET c.paper_id = $paper_id,
                c.paper_title = $paper_title,
                c.section_heading = $section_heading,
                c.page_number = $page_number,
                c.text = $text,
                c.entity_ids = $entity_ids,
                c.embedding = $embedding
            WITH c
            UNWIND $entity_ids AS eid
            MATCH (e:Entity {id: eid})
            MERGE (e)-[:MENTIONED_IN]->(c)
            """,
            {
                "chunk_id": chunk.chunk_id,
                "paper_id": chunk.paper_id,
                "paper_title": chunk.paper_title,
                "section_heading": chunk.section_heading,
                "page_number": chunk.page_number,
                "text": chunk.text,
                "entity_ids": chunk.entity_ids,
                "embedding": chunk.embedding,
            },
        )
        return chunk

    def list_chunks(self, entity_ids: list[str] | None = None) -> list[PaperChunk]:
        if entity_ids is None:
            result = self._tx.run("MATCH (c:Chunk) RETURN properties(c) AS props LIMIT 500")
        else:
            result = self._tx.run(
                """
                MATCH (e:Entity)-[:MENTIONED_IN]->(c:Chunk)
                WHERE e.id IN $entity_ids
                RETURN DISTINCT properties(c) AS props
                LIMIT 100
                """,
                {"entity_ids": entity_ids},
            )
        chunks: list[PaperChunk] = []
        for rec in result:
            p = rec["props"]
            chunks.append(
                PaperChunk(
                    chunk_id=p["chunk_id"],
                    paper_id=p["paper_id"],
                    paper_title=p.get("paper_title", ""),
                    section_heading=p.get("section_heading", "Body"),
                    page_number=int(p.get("page_number", 1)),
                    text=p["text"],
                    entity_ids=list(p.get("entity_ids") or []),
                    embedding=list(p["embedding"]) if p.get("embedding") is not None else None,
                )
            )
        return chunks

    def upsert_claim(self, claim: QuantitativeClaim) -> QuantitativeClaim:
        self._tx.run(
            """
            MERGE (cl:Claim {claim_id: $claim_id})
            SET cl.entity_id = $entity_id,
                cl.paper_id = $paper_id,
                cl.statement = $statement,
                cl.dataset = $dataset,
                cl.metric = $metric,
                cl.value = $value
            WITH cl
            OPTIONAL MATCH (e:Entity {id: $entity_id})
            FOREACH (_ IN CASE WHEN e IS NOT NULL THEN [1] ELSE [] END |
                MERGE (e)-[:HAS_CLAIM]->(cl)
            )
            """,
            {
                "claim_id": claim.claim_id,
                "entity_id": claim.entity_id,
                "paper_id": claim.paper_id,
                "statement": claim.statement,
                "dataset": claim.dataset,
                "metric": claim.metric,
                "value": claim.value,
            },
        )
        return claim

    def list_claims(self, entity_ids: list[str] | None = None) -> list[QuantitativeClaim]:
        if entity_ids is None:
            result = self._tx.run("MATCH (cl:Claim) RETURN properties(cl) AS props LIMIT 500")
        else:
            result = self._tx.run(
                """
                MATCH (cl:Claim)
                WHERE cl.entity_id IN $entity_ids
                RETURN properties(cl) AS props
                LIMIT 100
                """,
                {"entity_ids": entity_ids},
            )
        claims: list[QuantitativeClaim] = []
        for rec in result:
            p = rec["props"]
            claims.append(
                QuantitativeClaim(
                    claim_id=p["claim_id"],
                    entity_id=p["entity_id"],
                    paper_id=p["paper_id"],
                    statement=p["statement"],
                    dataset=p.get("dataset", ""),
                    metric=p.get("metric", ""),
                    value=p.get("value", ""),
                )
            )
        return claims

    def search_nodes_vector(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        index_name: str = "evograph_entity_embeddings",
    ) -> list[tuple[GraphNode, float]]:
        try:
            result = self._tx.run(
                """
                CALL db.index.vector.queryNodes($index_name, $top_k, $embedding)
                YIELD node, score
                RETURN properties(node) AS props, score
                """,
                {"index_name": index_name, "top_k": top_k, "embedding": query_embedding},
            )
            return [(self._node_from_record(rec["props"]), float(rec["score"])) for rec in result]
        except Exception:
            return []
