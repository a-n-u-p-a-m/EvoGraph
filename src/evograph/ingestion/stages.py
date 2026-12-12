"""Chain of Responsibility stages for Cold Path 1 Autonomous Ingestion Agent."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from evograph.graph.commands import (
    ApplyStructuralTagsCommand,
    CommandManager,
    GraphCommand,
    UpsertEdgeCommand,
    UpsertNodeCommand,
)
from evograph.graph.ontology import (
    EvolutionaryEdge,
    GraphNode,
    RelationType,
    StructuralAnalysisResult,
)
from evograph.graph.tarjan import TarjanStructuralEngine
from evograph.graph.uow import AbstractUnitOfWork
from evograph.ingestion.embeddings import EmbeddingProvider, cosine_similarity
from evograph.ingestion.parser import DocumentParser, ParsedPaper
from evograph.ingestion.queue import IngestionJob
from evograph.serving.client import CascadeRouterClient, LLMMessage, LLMRequest
from evograph.serving.schemas import (
    ClaimConflictArbitration,
    TaskRouteKind,
    TripletExtractionOutput,
    build_prefix_cached_system_prompt,
)

# Directional relation pairs considered semantically contradictory between identical endpoints.
_CONTRADICTORY_PAIRS: frozenset[tuple[RelationType, RelationType]] = frozenset(
    {
        (RelationType.EXTENDS_METHOD, RelationType.REFUTES_CLAIM),
        (RelationType.REFUTES_CLAIM, RelationType.EXTENDS_METHOD),
        (RelationType.ADAPTS_THEORY_FROM, RelationType.REFUTES_CLAIM),
        (RelationType.REFUTES_CLAIM, RelationType.ADAPTS_THEORY_FROM),
    }
)


class IngestionStatus(StrEnum):
    PENDING = "pending"
    PARSED = "parsed"
    EXTRACTED = "extracted"
    RESOLVED = "resolved"
    CONFLICTS_CHECKED = "conflicts_checked"
    AWAITING_HITL = "awaiting_hitl"
    COMMITTED = "committed"
    FAILED = "failed"


class HITLItem(BaseModel):
    """Single ambiguous entity merge, claim conflict, or low-confidence edge awaiting review."""

    item_id: str
    kind: Literal["ambiguous_entity_merge", "claim_conflict", "low_confidence_edge"]
    summary: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    payload: dict[str, Any] = Field(default_factory=dict)


class HITLDecision(BaseModel):
    """Human reviewer disposition applied when resuming a checkpointed ingestion thread."""

    item_id: str
    approved: bool
    override_target_id: str | None = None
    reviewer_note: str = ""


class IngestionState(BaseModel):
    """Serializable state carried through the Chain of Responsibility & PostgreSQL checkpoints."""

    thread_id: str
    job: IngestionJob
    status: IngestionStatus = IngestionStatus.PENDING
    parsed_paper: ParsedPaper | None = None
    extraction: TripletExtractionOutput | None = None
    extraction_attempts: int = 0
    extraction_feedback: str = ""
    resolved_nodes: list[GraphNode] = Field(default_factory=list)
    resolved_edges: list[EvolutionaryEdge] = Field(default_factory=list)
    entity_id_remap: dict[str, str] = Field(default_factory=dict)
    pending_hitl_items: list[HITLItem] = Field(default_factory=list)
    hitl_decisions: dict[str, HITLDecision] = Field(default_factory=dict)
    hitl_reviewed: bool = False
    structural_analysis: StructuralAnalysisResult | None = None
    committed_node_ids: list[str] = Field(default_factory=list)
    committed_edge_ids: list[str] = Field(default_factory=list)
    error: str | None = None


class IngestionStage(ABC):
    """Chain of Responsibility base handler for Cold Path 1 ingestion stages."""

    def __init__(self) -> None:
        self._next: IngestionStage | None = None

    @property
    @abstractmethod
    def name(self) -> str: ...

    def set_next(self, nxt: IngestionStage) -> IngestionStage:
        self._next = nxt
        return nxt

    @property
    def next_stage(self) -> IngestionStage | None:
        return self._next

    @abstractmethod
    async def process(self, state: IngestionState) -> IngestionState: ...

    async def handle(self, state: IngestionState) -> IngestionState:
        """Process this stage and automatically forward unless paused or failed."""
        updated = await self.process(state)
        if updated.status in {IngestionStatus.AWAITING_HITL, IngestionStatus.FAILED}:
            return updated
        if self._next is not None:
            return await self._next.handle(updated)
        return updated


class ParseStage(IngestionStage):
    """Stage 1: Parse PDF / Markdown into structured sections via Docling / MinerU."""

    def __init__(self, parser: DocumentParser) -> None:
        super().__init__()
        self._parser = parser

    @property
    def name(self) -> str:
        return "parse"

    async def process(self, state: IngestionState) -> IngestionState:
        if state.parsed_paper is None:
            state.parsed_paper = self._parser.parse(state.job)
        state.status = IngestionStatus.PARSED
        return state


class TripletExtractionStage(IngestionStage):
    """Stage 2: Extract typed entities & directional triplets via Qwen3-4B + xgrammar."""

    def __init__(self, cascade_client: CascadeRouterClient) -> None:
        super().__init__()
        self._cascade = cascade_client

    @property
    def name(self) -> str:
        return "extract_triplets"

    async def process(self, state: IngestionState) -> IngestionState:
        if state.parsed_paper is None:
            raise ValueError("Cannot extract triplets before document parsing.")

        state.extraction_attempts += 1
        sys_prompt = build_prefix_cached_system_prompt(
            "Extract canonical research entities and directional evolutionary triplets "
            "(EXTENDS_METHOD, REFUTES_CLAIM, ADAPTS_THEORY_FROM, BRIDGES_TO, etc.) "
            "as valid JSON matching TripletExtractionOutput."
        )
        feedback_clause = (
            f"\nPrevious attempt feedback (fix this): {state.extraction_feedback}\n"
            if state.extraction_feedback
            else ""
        )
        user_prompt = (
            f"Paper ID: {state.parsed_paper.paper_id}\n"
            f"Title: {state.parsed_paper.title}\n"
            f"{feedback_clause}\n"
            f"Content:\n{state.parsed_paper.full_markdown}"
        )

        resp = await self._cascade.generate(
            LLMRequest(
                messages=[
                    LLMMessage(role="system", content=sys_prompt),
                    LLMMessage(role="user", content=user_prompt),
                ],
                task_kind=TaskRouteKind.TRIPLET_EXTRACTION,
                response_schema=TripletExtractionOutput,
            )
        )
        if not isinstance(resp.parsed_output, TripletExtractionOutput):
            raise ValueError("Cascade did not return a valid TripletExtractionOutput.")

        state.extraction = resp.parsed_output
        state.status = IngestionStatus.EXTRACTED
        return state


class EntityResolutionStage(IngestionStage):
    """Stage 3: Resolve candidate entities against existing Neo4j nodes via cosine similarity."""

    def __init__(
        self,
        uow_factory: Callable[[], AbstractUnitOfWork],
        embedder: EmbeddingProvider,
        *,
        similarity_threshold: float = 0.85,
        auto_merge_margin: float = 0.07,
    ) -> None:
        super().__init__()
        self._uow_factory = uow_factory
        self._embedder = embedder
        self.similarity_threshold = similarity_threshold
        self.auto_merge_threshold = min(0.98, similarity_threshold + auto_merge_margin)

    @property
    def name(self) -> str:
        return "resolve_entities"

    async def process(self, state: IngestionState) -> IngestionState:
        if state.extraction is None:
            raise ValueError("Cannot resolve entities before triplet extraction.")

        with self._uow_factory() as uow:
            existing_nodes = uow.repo.list_nodes()

        existing_by_id = {n.id: n for n in existing_nodes}
        existing_embeddings: dict[str, list[float]] = {
            n.id: (n.embedding if n.embedding else self._embedder.embed(n.name))
            for n in existing_nodes
        }

        remap: dict[str, str] = {}
        resolved_nodes: list[GraphNode] = []

        for cand in state.extraction.entities:
            cand_vec = self._embedder.embed(cand.name)
            # Exact ID match merges automatically.
            if cand.canonical_id in existing_by_id:
                existing = existing_by_id[cand.canonical_id]
                merged_aliases = sorted(set(existing.aliases) | set(cand.aliases) | {cand.name})
                merged_papers = sorted(set(existing.source_papers) | {state.job.paper_id})
                updated = existing.model_copy(
                    update={
                        "aliases": merged_aliases,
                        "source_papers": merged_papers,
                        "embedding": existing.embedding or cand_vec,
                    }
                )
                remap[cand.canonical_id] = existing.id
                resolved_nodes.append(updated)
                continue

            best_id: str | None = None
            best_sim = -1.0
            for ex_id, ex_vec in existing_embeddings.items():
                sim = cosine_similarity(cand_vec, ex_vec)
                if sim > best_sim:
                    best_sim = sim
                    best_id = ex_id

            if best_id is not None and best_sim >= self.auto_merge_threshold:
                existing = existing_by_id[best_id]
                merged_aliases = sorted(set(existing.aliases) | set(cand.aliases) | {cand.name})
                merged_papers = sorted(set(existing.source_papers) | {state.job.paper_id})
                updated = existing.model_copy(
                    update={
                        "aliases": merged_aliases,
                        "source_papers": merged_papers,
                        "embedding": existing.embedding or cand_vec,
                    }
                )
                remap[cand.canonical_id] = existing.id
                resolved_nodes.append(updated)
            else:
                new_node = GraphNode(
                    id=cand.canonical_id,
                    name=cand.name,
                    entity_type=cand.entity_type,
                    domain=cand.domain,
                    description=cand.description,
                    year=state.job.year,
                    source_papers=[state.job.paper_id],
                    aliases=sorted(set(cand.aliases)),
                    embedding=cand_vec,
                )
                remap[cand.canonical_id] = new_node.id
                resolved_nodes.append(new_node)

                # Borderline match in [tau, tau_auto) is flagged for HITL merge review.
                if best_id is not None and best_sim >= self.similarity_threshold:
                    state.pending_hitl_items.append(
                        HITLItem(
                            item_id=f"merge:{cand.canonical_id}->{best_id}",
                            kind="ambiguous_entity_merge",
                            summary=(
                                f"Borderline match ({best_sim:.2f}): merge "
                                f"'{cand.name}' into '{existing_by_id[best_id].name}'?"
                            ),
                            confidence=round(best_sim, 4),
                            payload={
                                "candidate_id": cand.canonical_id,
                                "existing_id": best_id,
                                "similarity": round(best_sim, 4),
                            },
                        )
                    )

        # Remap triplets to resolved canonical node IDs and drop degenerate self-loops.
        resolved_edges: list[EvolutionaryEdge] = []
        for triplet in state.extraction.triplets:
            src = remap.get(triplet.source_id, triplet.source_id)
            tgt = remap.get(triplet.target_id, triplet.target_id)
            if src == tgt:
                continue
            resolved_edges.append(
                EvolutionaryEdge(
                    source_id=src,
                    target_id=tgt,
                    relation_type=triplet.relation_type,
                    confidence=triplet.confidence,
                    evidence=triplet.evidence,
                    source_paper=state.job.paper_id,
                )
            )

        state.entity_id_remap = remap
        state.resolved_nodes = resolved_nodes
        state.resolved_edges = resolved_edges
        state.status = IngestionStatus.RESOLVED
        return state


class ConflictCheckStage(IngestionStage):
    """Stage 4: Detect claim contradictions and arbitrate via Qwen3-30B-A3B (Thinking mode)."""

    def __init__(
        self,
        uow_factory: Callable[[], AbstractUnitOfWork],
        cascade_client: CascadeRouterClient,
        *,
        hitl_confidence_threshold: float = 0.75,
    ) -> None:
        super().__init__()
        self._uow_factory = uow_factory
        self._cascade = cascade_client
        self._hitl_confidence_threshold = hitl_confidence_threshold

    @property
    def name(self) -> str:
        return "conflict_check"

    async def process(self, state: IngestionState) -> IngestionState:
        with self._uow_factory() as uow:
            existing_edges = uow.repo.list_edges()

        existing_by_pair: dict[tuple[str, str], list[EvolutionaryEdge]] = {}
        for edge in existing_edges:
            existing_by_pair.setdefault((edge.source_id, edge.target_id), []).append(edge)

        final_edges: list[EvolutionaryEdge] = []
        for candidate in state.resolved_edges:
            prior_edges = existing_by_pair.get((candidate.source_id, candidate.target_id), [])
            contradicting = [
                pe
                for pe in prior_edges
                if (pe.relation_type, candidate.relation_type) in _CONTRADICTORY_PAIRS
            ]

            if contradicting:
                sys_prompt = build_prefix_cached_system_prompt(
                    "Arbitrate a contradictory scientific claim between an existing graph edge "
                    "and a newly extracted edge. Return ClaimConflictArbitration JSON."
                )
                user_prompt = (
                    f"Existing edge: {contradicting[0].source_id} "
                    f"--{contradicting[0].relation_type.value}--> {contradicting[0].target_id} "
                    f"(evidence: {contradicting[0].evidence})\n"
                    f"New edge: {candidate.source_id} "
                    f"--{candidate.relation_type.value}--> {candidate.target_id} "
                    f"(evidence: {candidate.evidence})"
                )
                arb_resp = await self._cascade.generate(
                    LLMRequest(
                        messages=[
                            LLMMessage(role="system", content=sys_prompt),
                            LLMMessage(role="user", content=user_prompt),
                        ],
                        task_kind=TaskRouteKind.CONFLICT_ARBITRATION,
                        response_schema=ClaimConflictArbitration,
                    )
                )
                arbitration = arb_resp.parsed_output
                if isinstance(arbitration, ClaimConflictArbitration) and (
                    arbitration.verdict == "escalate_hitl"
                    or arbitration.confidence < self._hitl_confidence_threshold
                ):
                    state.pending_hitl_items.append(
                        HITLItem(
                            item_id=f"conflict:{candidate.id}",
                            kind="claim_conflict",
                            summary=arbitration.explanation,
                            confidence=arbitration.confidence,
                            payload={
                                "edge_id": candidate.id,
                                "existing_edge_id": contradicting[0].id,
                                "verdict": arbitration.verdict,
                            },
                        )
                    )
                elif (
                    isinstance(arbitration, ClaimConflictArbitration)
                    and arbitration.winning_relation is not None
                ):
                    candidate = EvolutionaryEdge(
                        source_id=candidate.source_id,
                        target_id=candidate.target_id,
                        relation_type=arbitration.winning_relation,
                        confidence=arbitration.confidence,
                        evidence=candidate.evidence,
                        source_paper=candidate.source_paper,
                        metadata={"arbitration": arbitration.explanation},
                    )

            if candidate.confidence < self._hitl_confidence_threshold:
                state.pending_hitl_items.append(
                    HITLItem(
                        item_id=f"low_conf:{candidate.id}",
                        kind="low_confidence_edge",
                        summary=(
                            f"Low confidence ({candidate.confidence:.2f}) edge "
                            f"{candidate.source_id} --{candidate.relation_type.value}--> "
                            f"{candidate.target_id}"
                        ),
                        confidence=candidate.confidence,
                        payload={"edge_id": candidate.id},
                    )
                )

            final_edges.append(candidate)

        state.resolved_edges = final_edges
        state.status = IngestionStatus.CONFLICTS_CHECKED
        return state


class HITLGateStage(IngestionStage):
    """Stage 5: Pause execution when HITL items exist; apply reviewer decisions on resume."""

    @property
    def name(self) -> str:
        return "hitl_gate"

    async def process(self, state: IngestionState) -> IngestionState:
        if state.pending_hitl_items and not state.hitl_reviewed:
            state.status = IngestionStatus.AWAITING_HITL
            return state

        if state.pending_hitl_items and state.hitl_reviewed:
            rejected_edge_ids: set[str] = set()
            approved_merges: dict[str, str] = {}

            for item in state.pending_hitl_items:
                decision = state.hitl_decisions.get(item.item_id)
                if item.kind == "ambiguous_entity_merge":
                    if decision and decision.approved:
                        cand_id = str(item.payload["candidate_id"])
                        target_id = decision.override_target_id or str(item.payload["existing_id"])
                        approved_merges[cand_id] = target_id
                elif item.kind in {"claim_conflict", "low_confidence_edge"} and (
                    decision is None or not decision.approved
                ):
                    rejected_edge_ids.add(str(item.payload["edge_id"]))

            if approved_merges:
                state.resolved_nodes = [
                    n for n in state.resolved_nodes if n.id not in approved_merges
                ]
                remapped_edges: list[EvolutionaryEdge] = []
                for edge in state.resolved_edges:
                    if edge.id in rejected_edge_ids:
                        continue
                    src = approved_merges.get(edge.source_id, edge.source_id)
                    tgt = approved_merges.get(edge.target_id, edge.target_id)
                    if src != tgt:
                        remapped_edges.append(
                            EvolutionaryEdge(
                                source_id=src,
                                target_id=tgt,
                                relation_type=edge.relation_type,
                                confidence=edge.confidence,
                                evidence=edge.evidence,
                                source_paper=edge.source_paper,
                                metadata=edge.metadata,
                            )
                        )
                state.resolved_edges = remapped_edges
            elif rejected_edge_ids:
                state.resolved_edges = [
                    e for e in state.resolved_edges if e.id not in rejected_edge_ids
                ]

            # Clear paused status so Chain of Responsibility forwards to AtomicCommitAndTarjanStage.
            state.status = IngestionStatus.CONFLICTS_CHECKED

        return state


class AtomicCommitAndTarjanStage(IngestionStage):
    """Stage 6: Atomically commit nodes/edges via CommandManager + incremental Tarjan update."""

    def __init__(
        self,
        command_manager: CommandManager,
        uow_factory: Callable[[], AbstractUnitOfWork],
        tarjan_engine: TarjanStructuralEngine,
        *,
        last_analysis_holder: dict[str, StructuralAnalysisResult | None],
    ) -> None:
        super().__init__()
        self._commands = command_manager
        self._uow_factory = uow_factory
        self._tarjan = tarjan_engine
        self._last_analysis_holder = last_analysis_holder

    @property
    def name(self) -> str:
        return "atomic_commit_and_tarjan"

    async def process(self, state: IngestionState) -> IngestionState:
        mutation_commands: list[GraphCommand] = [
            UpsertNodeCommand(node) for node in state.resolved_nodes
        ]
        # Keep only edges whose endpoints exist either in resolved_nodes or committed graph.
        with self._uow_factory() as uow:
            existing_ids = {n.id for n in uow.repo.list_nodes()}
        available_ids = existing_ids | {n.id for n in state.resolved_nodes}

        valid_edges = [
            e
            for e in state.resolved_edges
            if e.source_id in available_ids and e.target_id in available_ids
        ]
        mutation_commands.extend(UpsertEdgeCommand(edge) for edge in valid_edges)

        if mutation_commands:
            self._commands.execute_batch(mutation_commands)

        with self._uow_factory() as uow:
            all_nodes = uow.repo.list_nodes()
            all_edges = uow.repo.list_edges()

        touched: set[str] = {n.id for n in state.resolved_nodes}
        for edge in valid_edges:
            touched.add(edge.source_id)
            touched.add(edge.target_id)

        prev_analysis = self._last_analysis_holder.get("latest")
        if prev_analysis is None:
            analysis = self._tarjan.analyze(all_nodes, all_edges)
        else:
            analysis = self._tarjan.recompute_incremental(
                previous=prev_analysis,
                nodes=all_nodes,
                edges=all_edges,
                touched_node_ids=touched,
            )

        self._commands.execute_batch([ApplyStructuralTagsCommand(analysis)])
        self._last_analysis_holder["latest"] = analysis

        state.structural_analysis = analysis
        state.committed_node_ids = [n.id for n in state.resolved_nodes]
        state.committed_edge_ids = [e.id for e in valid_edges]
        state.status = IngestionStatus.COMMITTED
        return state
