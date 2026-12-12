"""xgrammar guided-decoding schemas and static prefix-cached prompts for EvoGraph."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from evograph.graph.ontology import Domain, EntityType, RelationType

# Byte-identical static prefix placed at the start of system prompts so vLLM's
# Automatic Prefix Caching (APC) reuses KV-cache blocks across requests.
STATIC_GRAPH_SCHEMA_PREFIX = """You are EvoGraph, a scientific research-evolution reasoning engine.
Domains: mechanistic_interpretability, graph_ml, causal_ai, cross_domain.
Node label: :Entity {id, name, entity_type, domain, description, year,
is_articulation, component_id}.
Entity types: PAPER, METHOD, CONCEPT, THEORY, CLAIM, CIRCUIT, ARCHITECTURE, DATASET, MODEL, TOOL.
Directional relationship types:
- EXTENDS_METHOD
- REFUTES_CLAIM
- ADAPTS_THEORY_FROM
- INTRODUCES
- USES_METHOD
- EVALUATES_ON
- BRIDGES_TO
- CITES
Edge properties: {id, confidence, evidence, source_paper, is_bridge, is_cross_domain}.
Rules:
1. Always ground claims strictly in retrieved graph entities and edges.
2. Never emit mutating Cypher clauses (CREATE, MERGE, DELETE, SET, REMOVE, DROP) on the query path.
3. Return strictly schema-compliant JSON with no trailing commentary."""

# Read-only Cypher EBNF grammar compatible with xgrammar guided_grammar constraints.
READ_ONLY_CYPHER_GRAMMAR = r"""
root ::= match_clause optional_where return_clause optional_limit
match_clause ::= "MATCH " pattern
pattern ::= [^\r\n]+
optional_where ::= "" | "\nWHERE " [^\r\n]+
return_clause ::= "\nRETURN " [^\r\n]+
optional_limit ::= "" | "\nLIMIT " [0-9]+
""".strip()


class TaskRouteKind(StrEnum):
    """Task families determining fast-path (Qwen3-4B) vs escalation (Qwen3-30B-A3B)."""

    ROUTING = "routing"
    ENTITY_RESOLUTION = "entity_resolution"
    NL2CYPHER_1HOP = "nl2cypher_1hop"
    TRIPLET_EXTRACTION = "triplet_extraction"
    CROSS_DOMAIN_SYNTHESIS = "cross_domain_synthesis"
    CONFLICT_ARBITRATION = "conflict_arbitration"


class ExtractedEntity(BaseModel):
    """Structured entity emitted by Qwen3-4B during Cold Path 1 extraction."""

    canonical_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    entity_type: EntityType
    domain: Domain
    description: str = ""
    aliases: list[str] = Field(default_factory=list)


class ExtractedTriplet(BaseModel):
    """Structured directional evolutionary triplet extracted from a paper chunk."""

    source_id: str = Field(..., min_length=1)
    target_id: str = Field(..., min_length=1)
    relation_type: RelationType
    confidence: float = Field(..., ge=0.0, le=1.0)
    evidence: str = Field(..., min_length=1)


class TripletExtractionOutput(BaseModel):
    """xgrammar-enforced JSON output for paper triplet extraction."""

    paper_id: str = Field(..., min_length=1)
    entities: list[ExtractedEntity] = Field(default_factory=list)
    triplets: list[ExtractedTriplet] = Field(default_factory=list)


class EntityResolutionDecision(BaseModel):
    """Decision on whether a candidate entity merges into an existing Neo4j node."""

    candidate_id: str = Field(..., min_length=1)
    matched_existing_id: str | None = None
    action: Literal["merge", "create_new", "escalate_hitl"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    rationale: str = ""


class ClaimConflictArbitration(BaseModel):
    """Structured arbitration output from Qwen3-30B-A3B (Thinking mode)."""

    verdict: Literal["refutes", "complementary", "context_dependent", "escalate_hitl"]
    winning_relation: RelationType | None = None
    confidence: float = Field(..., ge=0.0, le=1.0)
    explanation: str = Field(..., min_length=1)


class QueryComplexityRoute(BaseModel):
    """Hot-path complexity classification deciding fast-path vs MoE cascade."""

    complexity: Literal["simple_1hop", "multi_hop", "cross_domain_bridge"]
    estimated_hops: int = Field(..., ge=1, le=5)
    target_domains: list[Domain] = Field(default_factory=list)
    use_large_model: bool
    confidence: float = Field(..., ge=0.0, le=1.0)


class NL2CypherOutput(BaseModel):
    """Structured Cypher generation payload validated downstream by the Cypher AST rail."""

    cypher: str = Field(..., min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)
    explanation: str = ""


class CitationRef(BaseModel):
    """Explicit graph provenance linking a claim back to a node or edge ID."""

    entity_id: str = Field(..., min_length=1)
    edge_id: str | None = None
    source_paper: str = ""


class GroundedAnswerOutput(BaseModel):
    """Final structured hot-path response verified by output grounding guardrails."""

    answer: str = Field(..., min_length=1)
    citations: list[CitationRef] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)
    abstained: bool = False


def build_prefix_cached_system_prompt(task_instruction: str) -> str:
    """Attach task-specific instructions strictly AFTER the static schema prefix."""
    return f"{STATIC_GRAPH_SCHEMA_PREFIX}\n\nTask Instruction:\n{task_instruction.strip()}"


def build_vllm_guided_decoding_extra_body(
    *,
    response_schema: type[BaseModel] | None = None,
    guided_grammar: str | None = None,
    thinking_mode: bool = False,
    enable_guided_decoding: bool = True,
) -> dict[str, Any]:
    """Construct the vLLM OpenAI-compatible `extra_body` payload for xgrammar + Qwen3."""
    extra_body: dict[str, Any] = {
        "chat_template_kwargs": {"enable_thinking": thinking_mode},
    }
    if not enable_guided_decoding:
        return extra_body

    if response_schema is not None and guided_grammar is not None:
        raise ValueError("Specify either response_schema or guided_grammar, not both.")

    if response_schema is not None:
        extra_body["guided_json"] = response_schema.model_json_schema()
        extra_body["guided_decoding_backend"] = "xgrammar"
    elif guided_grammar is not None:
        extra_body["guided_grammar"] = guided_grammar
        extra_body["guided_decoding_backend"] = "xgrammar"

    return extra_body
