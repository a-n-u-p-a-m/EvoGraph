"""Multi-domain typed evolutionary ontology for EvoGraph.

Models research concepts, methods, claims, and papers across three interconnected domains:
Mechanistic Interpretability, GraphML, and Causal AI, linked via directional evolutionary
relationships and Tarjan structural annotations (articulation nodes and bridge edges).
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class Domain(StrEnum):
    """Target research domains modeled in EvoGraph."""

    MECHANISTIC_INTERPRETABILITY = "mechanistic_interpretability"
    GRAPH_ML = "graph_ml"
    CAUSAL_AI = "causal_ai"
    CROSS_DOMAIN = "cross_domain"


class EntityType(StrEnum):
    """Typed node categories in the research-evolution knowledge graph."""

    PAPER = "PAPER"
    METHOD = "METHOD"
    CONCEPT = "CONCEPT"
    THEORY = "THEORY"
    CLAIM = "CLAIM"
    CIRCUIT = "CIRCUIT"
    ARCHITECTURE = "ARCHITECTURE"
    DATASET = "DATASET"
    MODEL = "MODEL"
    TOOL = "TOOL"


class RelationType(StrEnum):
    """Directional evolutionary relationship types between graph entities."""

    EXTENDS_METHOD = "EXTENDS_METHOD"
    REFUTES_CLAIM = "REFUTES_CLAIM"
    ADAPTS_THEORY_FROM = "ADAPTS_THEORY_FROM"
    INTRODUCES = "INTRODUCES"
    USES_METHOD = "USES_METHOD"
    EVALUATES_ON = "EVALUATES_ON"
    BRIDGES_TO = "BRIDGES_TO"
    CITES = "CITES"


def make_edge_id(source_id: str, relation_type: RelationType, target_id: str) -> str:
    """Build a deterministic canonical edge identifier."""
    return f"{source_id.strip()}::{relation_type.value}::{target_id.strip()}"


class GraphNode(BaseModel):
    """Canonical entity node stored in Neo4j with optional vector embedding and Tarjan tags."""

    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    entity_type: EntityType
    domain: Domain
    description: str = ""
    year: int | None = Field(default=None, ge=1900, le=2100)
    source_papers: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    embedding: list[float] | None = None
    is_articulation: bool = False
    component_id: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("id", "name")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Identifier and name must be non-empty strings.")
        return cleaned

    @field_validator("embedding")
    @classmethod
    def _validate_embedding(cls, value: list[float] | None) -> list[float] | None:
        if value is not None and len(value) == 0:
            raise ValueError("Embedding vector must not be empty when provided.")
        return value


class EvolutionaryEdge(BaseModel):
    """Directional typed relationship capturing intellectual evolution across papers/concepts."""

    id: str = ""
    source_id: str = Field(..., min_length=1)
    target_id: str = Field(..., min_length=1)
    relation_type: RelationType
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    evidence: str = ""
    source_paper: str = ""
    is_bridge: bool = False
    is_cross_domain: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("source_id", "target_id")
    @classmethod
    def _strip_endpoint(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Edge endpoint ID must be non-empty.")
        return cleaned

    @model_validator(mode="after")
    def _validate_and_finalize(self) -> EvolutionaryEdge:
        if self.source_id == self.target_id:
            raise ValueError(f"Self-loop edges are not permitted: {self.source_id!r}")
        if not self.id.strip():
            self.id = make_edge_id(self.source_id, self.relation_type, self.target_id)
        return self


class StructuralAnalysisResult(BaseModel):
    """Output of the Tarjan structural analysis engine."""

    articulation_node_ids: set[str] = Field(default_factory=set)
    bridge_edge_ids: set[str] = Field(default_factory=set)
    cross_domain_edge_ids: set[str] = Field(default_factory=set)
    component_by_node: dict[str, int] = Field(default_factory=dict)
    component_count: int = 0


class PaperChunk(BaseModel):
    """Section-aware PDF passage linked to graph entities for dual-level GraphRAG evidence."""

    chunk_id: str = Field(..., min_length=1)
    paper_id: str = Field(..., min_length=1)
    paper_title: str = ""
    section_heading: str = "Body"
    page_number: int = Field(default=1, ge=1)
    text: str = Field(..., min_length=1)
    entity_ids: list[str] = Field(default_factory=list)
    embedding: list[float] | None = None


class QuantitativeClaim(BaseModel):
    """Structured empirical claim enabling precise REFUTES_CLAIM comparisons."""

    claim_id: str = Field(..., min_length=1)
    entity_id: str = Field(..., min_length=1)
    paper_id: str = Field(..., min_length=1)
    statement: str = Field(..., min_length=1)
    dataset: str = ""
    metric: str = ""
    value: str = ""
