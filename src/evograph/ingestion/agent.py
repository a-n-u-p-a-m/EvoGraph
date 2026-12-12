"""Cyclic LangGraph-compatible Ingestion Agent and Redis Streams worker for Cold Path 1."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from evograph.graph.commands import CommandManager
from evograph.graph.ontology import StructuralAnalysisResult
from evograph.graph.tarjan import TarjanStructuralEngine
from evograph.graph.uow import AbstractUnitOfWork
from evograph.ingestion.checkpoints import CheckpointStore
from evograph.ingestion.embeddings import EmbeddingProvider
from evograph.ingestion.parser import DocumentParser
from evograph.ingestion.queue import IngestionJob, IngestionStreamQueue
from evograph.ingestion.stages import (
    AtomicCommitAndTarjanStage,
    ConflictCheckStage,
    EntityResolutionStage,
    HITLDecision,
    HITLGateStage,
    IngestionState,
    IngestionStatus,
    ParseStage,
    TripletExtractionStage,
)
from evograph.serving.client import CascadeRouterClient


class IngestionAgent:
    """Cyclic state machine orchestrating Cold Path 1 with checkpointed HITL pause/resume."""

    def __init__(
        self,
        *,
        parser: DocumentParser,
        cascade_client: CascadeRouterClient,
        uow_factory: Callable[[], AbstractUnitOfWork],
        command_manager: CommandManager,
        checkpoint_store: CheckpointStore,
        embedder: EmbeddingProvider,
        tarjan_engine: TarjanStructuralEngine | None = None,
        entity_resolution_threshold: float = 0.85,
        hitl_confidence_threshold: float = 0.75,
        max_extraction_retries: int = 2,
    ) -> None:
        self.checkpoint_store = checkpoint_store
        self.command_manager = command_manager
        self.max_extraction_retries = max_extraction_retries
        self._last_analysis_holder: dict[str, StructuralAnalysisResult | None] = {"latest": None}

        self.parse_stage = ParseStage(parser)
        self.extract_stage = TripletExtractionStage(cascade_client)
        self.resolve_stage = EntityResolutionStage(
            uow_factory=uow_factory,
            embedder=embedder,
            similarity_threshold=entity_resolution_threshold,
        )
        self.conflict_stage = ConflictCheckStage(
            uow_factory=uow_factory,
            cascade_client=cascade_client,
            hitl_confidence_threshold=hitl_confidence_threshold,
        )
        self.hitl_stage = HITLGateStage()
        self.commit_stage = AtomicCommitAndTarjanStage(
            command_manager=command_manager,
            uow_factory=uow_factory,
            tarjan_engine=tarjan_engine or TarjanStructuralEngine(),
            last_analysis_holder=self._last_analysis_holder,
        )

        # Wire Chain of Responsibility for post-extraction stages.
        self.resolve_stage.set_next(self.conflict_stage).set_next(self.hitl_stage).set_next(
            self.commit_stage
        )

    def _checkpoint(self, state: IngestionState) -> None:
        self.checkpoint_store.save(
            thread_id=state.thread_id,
            status=state.status.value,
            state_json=state.model_dump_json(),
        )

    async def ingest(self, job: IngestionJob) -> IngestionState:
        """Run the cyclic ingestion state machine from Parse through Commit (or HITL pause)."""
        state = IngestionState(thread_id=job.job_id, job=job)
        self._checkpoint(state)

        try:
            # Step 1: Parse document
            state = await self.parse_stage.process(state)
            self._checkpoint(state)

            # Step 2: Cyclic extraction loop with corrective self-retry if empty
            while True:
                state = await self.extract_stage.process(state)
                self._checkpoint(state)

                if state.extraction and state.extraction.entities:
                    break
                if state.extraction_attempts > self.max_extraction_retries:
                    state.status = IngestionStatus.FAILED
                    state.error = "Triplet extraction returned zero entities after retries."
                    self._checkpoint(state)
                    return state
                state.extraction_feedback = (
                    "Previous extraction returned 0 entities. Identify at least the primary "
                    "paper method/concept and its evolutionary relationships."
                )

            # Steps 3 -> 4 -> 5 -> 6 via Chain of Responsibility
            state = await self.resolve_stage.process(state)
            self._checkpoint(state)

            state = await self.conflict_stage.process(state)
            self._checkpoint(state)

            state = await self.hitl_stage.process(state)
            self._checkpoint(state)
            if state.status == IngestionStatus.AWAITING_HITL:
                return state

            state = await self.commit_stage.process(state)
            self._checkpoint(state)
            return state
        except Exception as exc:
            state.status = IngestionStatus.FAILED
            state.error = f"{type(exc).__name__}: {exc}"
            self._checkpoint(state)
            return state

    async def resume_after_hitl(
        self,
        thread_id: str,
        decisions: list[HITLDecision],
    ) -> IngestionState:
        """Load a paused HITL checkpoint, apply reviewer decisions, and complete atomic commit."""
        record = self.checkpoint_store.load(thread_id)
        if record is None:
            raise KeyError(f"No checkpoint found for thread_id={thread_id!r}.")

        state = IngestionState.model_validate_json(record.state_json)
        if state.status != IngestionStatus.AWAITING_HITL:
            raise ValueError(
                f"Thread {thread_id!r} is in status {state.status.value!r}, not awaiting_hitl."
            )

        state.hitl_decisions = {d.item_id: d for d in decisions}
        state.hitl_reviewed = True

        # Execute HITLGateStage -> AtomicCommitAndTarjanStage via Chain of Responsibility
        state = await self.hitl_stage.handle(state)
        self._checkpoint(state)
        return state

    def rollback_last_commit(self) -> list[str]:
        """Undo the last atomic graph mutation batch (tags + nodes/edges) for HITL reversal."""
        undone: list[str] = []
        if self.command_manager.can_undo:
            undone.extend(self.command_manager.undo_last())  # Undo structural tags
        if self.command_manager.can_undo:
            undone.extend(self.command_manager.undo_last())  # Undo node/edge mutations
        self._last_analysis_holder["latest"] = None
        return undone

    def build_langgraph_workflow(self) -> Any:
        """Compile this cyclic state machine into a native LangGraph StateGraph when installed."""
        from langgraph.graph import END, START, StateGraph

        graph = StateGraph(IngestionState)
        graph.add_node("parse", self.parse_stage.process)
        graph.add_node("extract", self.extract_stage.process)
        graph.add_node("resolve", self.resolve_stage.process)
        graph.add_node("conflict_check", self.conflict_stage.process)
        graph.add_node("hitl_gate", self.hitl_stage.process)
        graph.add_node("commit_tarjan", self.commit_stage.process)

        graph.add_edge(START, "parse")
        graph.add_edge("parse", "extract")

        def _after_extract(st: IngestionState) -> str:
            if st.extraction and st.extraction.entities:
                return "resolve"
            if st.extraction_attempts <= self.max_extraction_retries:
                return "extract"
            return str(END)

        def _after_hitl(st: IngestionState) -> str:
            if st.status == IngestionStatus.AWAITING_HITL:
                return str(END)
            return "commit_tarjan"

        graph.add_conditional_edges(
            "extract", _after_extract, {"resolve": "resolve", "extract": "extract", END: END}
        )
        graph.add_edge("resolve", "conflict_check")
        graph.add_edge("conflict_check", "hitl_gate")
        graph.add_conditional_edges(
            "hitl_gate", _after_hitl, {"commit_tarjan": "commit_tarjan", END: END}
        )
        graph.add_edge("commit_tarjan", END)
        return graph.compile()


class IngestionStreamWorker:
    """Async Redis Streams consumer driving Cold Path 1 with DLQ routing on failure."""

    def __init__(
        self,
        queue: IngestionStreamQueue,
        agent: IngestionAgent,
        *,
        consumer_name: str = "worker-1",
    ) -> None:
        self._queue = queue
        self._agent = agent
        self._consumer_name = consumer_name

    async def process_once(self, batch_size: int = 10, block_ms: int = 100) -> list[IngestionState]:
        """Consume and process a single batch of stream messages."""
        await self._queue.ensure_group()
        messages = await self._queue.read_batch(
            consumer_name=self._consumer_name,
            count=batch_size,
            block_ms=block_ms,
        )
        states: list[IngestionState] = []
        for msg in messages:
            state = await self._agent.ingest(msg.job)
            if state.status in {IngestionStatus.COMMITTED, IngestionStatus.AWAITING_HITL}:
                await self._queue.ack(msg.message_id)
            else:
                await self._queue.send_to_dlq(msg, state.error or "Unknown ingestion failure")
            states.append(state)
        return states
