"""Layer 1 tests for Cold Path 1: Streams, Cyclic Agent, HITL, Golden Corpus, and Track 5."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import pytest

from evograph.config import ServingConfig
from evograph.graph.commands import CommandManager, UpsertEdgeCommand, UpsertNodeCommand
from evograph.graph.ontology import (
    Domain,
    EntityType,
    EvolutionaryEdge,
    GraphNode,
    RelationType,
)
from evograph.graph.repository import InMemoryGraphStore
from evograph.graph.uow import InMemoryUnitOfWork
from evograph.ingestion.agent import IngestionAgent, IngestionStreamWorker
from evograph.ingestion.checkpoints import InMemoryCheckpointStore
from evograph.ingestion.embeddings import CharNgramHashEmbedder
from evograph.ingestion.parser import StructuredTextParser
from evograph.ingestion.queue import IngestionJob, InMemoryStreamQueue
from evograph.ingestion.seed_corpus import (
    GOLDEN_MULTIHOP_QUESTIONS,
    build_golden_30_paper_corpus,
    seed_golden_corpus,
)
from evograph.ingestion.stages import HITLDecision, IngestionStatus
from evograph.ingestion.track5_eval import run_track5_entity_resolution_sweep
from evograph.serving.client import CascadeRouterClient


class _ScriptedTransport:
    def __init__(self, responses_by_url: dict[str, list[dict[str, Any]]]) -> None:
        self.responses_by_url = responses_by_url
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def chat_completion(
        self,
        base_url: str,
        payload: dict[str, Any],
        timeout_seconds: float,
    ) -> dict[str, Any]:
        self.calls.append((base_url, payload))
        return self.responses_by_url[base_url].pop(0)

    async def stream_chat_completion(
        self,
        base_url: str,
        payload: dict[str, Any],
        timeout_seconds: float,
    ) -> AsyncIterator[str]:
        if False:
            yield ""


def _chat(payload_obj: dict[str, Any], thinking: str = "") -> dict[str, Any]:
    body = json.dumps(payload_obj)
    content = f"<think>{thinking}</think>\n{body}" if thinking else body
    return {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 50},
    }


def _make_agent(
    store: InMemoryGraphStore,
    transport: _ScriptedTransport,
    checkpoints: InMemoryCheckpointStore,
) -> IngestionAgent:
    cfg = ServingConfig()
    cascade = CascadeRouterClient.from_config(cfg, transport=transport)
    return IngestionAgent(
        parser=StructuredTextParser(),
        cascade_client=cascade,
        uow_factory=lambda: InMemoryUnitOfWork(store),
        command_manager=CommandManager(lambda: InMemoryUnitOfWork(store)),
        checkpoint_store=checkpoints,
        embedder=CharNgramHashEmbedder(dim=128),
        entity_resolution_threshold=0.85,
        hitl_confidence_threshold=0.75,
        max_extraction_retries=2,
    )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_stream_worker_cyclic_retry_atomic_commit_and_tarjan_update() -> None:
    cfg = ServingConfig()
    small_url = cfg.small_model.base_url

    # Attempt 1 returns 0 entities -> agent loops back with feedback; Attempt 2 succeeds.
    empty_extract = {"paper_id": "p_bridge", "entities": [], "triplets": []}
    good_extract = {
        "paper_id": "p_bridge",
        "entities": [
            {
                "canonical_id": "act_patch",
                "name": "Activation Patching",
                "entity_type": "METHOD",
                "domain": "mechanistic_interpretability",
                "description": "Causal activation swap",
                "aliases": [],
            },
            {
                "canonical_id": "causal_abs",
                "name": "Causal Abstraction",
                "entity_type": "THEORY",
                "domain": "causal_ai",
                "description": "High-level causal alignment",
                "aliases": [],
            },
        ],
        "triplets": [
            {
                "source_id": "act_patch",
                "target_id": "causal_abs",
                "relation_type": "BRIDGES_TO",
                "confidence": 0.93,
                "evidence": "Activation patching implements interchange interventions.",
            }
        ],
    }

    transport = _ScriptedTransport({small_url: [_chat(empty_extract), _chat(good_extract)]})
    store = InMemoryGraphStore()
    checkpoints = InMemoryCheckpointStore()
    agent = _make_agent(store, transport, checkpoints)

    queue = InMemoryStreamQueue()
    worker = IngestionStreamWorker(queue=queue, agent=agent)
    job = IngestionJob(
        job_id="job-001",
        paper_id="p_bridge",
        title="Bridging Patching and Causality",
        year=2024,
        raw_text=(
            "# Abstract\nActivation patching implements causal abstraction.\n# Method\nDetails."
        ),
    )
    msg_id = await queue.enqueue(job)
    states = await worker.process_once(batch_size=5)

    assert len(states) == 1
    final_state = states[0]
    assert final_state.status == IngestionStatus.COMMITTED
    assert final_state.extraction_attempts == 2
    assert msg_id in queue.acked_ids
    assert len(queue.dlq_entries) == 0
    assert set(store.nodes.keys()) == {"act_patch", "causal_abs"}

    edge_id = "act_patch::BRIDGES_TO::causal_abs"
    assert store.edges[edge_id].is_bridge is True
    assert store.edges[edge_id].is_cross_domain is True

    saved_cp = checkpoints.load("job-001")
    assert saved_cp is not None
    assert saved_cp.status == IngestionStatus.COMMITTED.value


@pytest.mark.unit
@pytest.mark.asyncio
async def test_conflict_arbitration_hitl_pause_resume_and_reversible_rollback() -> None:
    cfg = ServingConfig()
    small_url = cfg.small_model.base_url
    large_url = cfg.large_model.base_url

    store = InMemoryGraphStore()
    cmd_mgr = CommandManager(lambda: InMemoryUnitOfWork(store))
    # Pre-seed an existing EXTENDS_METHOD edge so a new REFUTES_CLAIM triggers conflict arbitration.
    cmd_mgr.execute_batch(
        [
            UpsertNodeCommand(
                GraphNode(
                    id="gnn_exp",
                    name="GNN Explainer",
                    entity_type=EntityType.METHOD,
                    domain=Domain.GRAPH_ML,
                )
            ),
            UpsertNodeCommand(
                GraphNode(
                    id="causal_gnn",
                    name="Causal GNNs",
                    entity_type=EntityType.ARCHITECTURE,
                    domain=Domain.GRAPH_ML,
                )
            ),
            UpsertEdgeCommand(
                EvolutionaryEdge(
                    source_id="causal_gnn",
                    target_id="gnn_exp",
                    relation_type=RelationType.EXTENDS_METHOD,
                    confidence=0.90,
                    evidence="Initial claim that CAL extends GNNExplainer.",
                )
            ),
        ]
    )

    contradictory_extract = {
        "paper_id": "p_cal_refutes",
        "entities": [
            {
                "canonical_id": "causal_gnn",
                "name": "Causal GNNs",
                "entity_type": "ARCHITECTURE",
                "domain": "graph_ml",
                "description": "",
                "aliases": [],
            },
            {
                "canonical_id": "gnn_exp",
                "name": "GNN Explainer",
                "entity_type": "METHOD",
                "domain": "graph_ml",
                "description": "",
                "aliases": [],
            },
        ],
        "triplets": [
            {
                "source_id": "causal_gnn",
                "target_id": "gnn_exp",
                "relation_type": "REFUTES_CLAIM",
                "confidence": 0.88,
                "evidence": "CAL refutes correlational masks in GNNExplainer.",
            }
        ],
    }
    arbitration_escalate = {
        "verdict": "escalate_hitl",
        "winning_relation": "REFUTES_CLAIM",
        "confidence": 0.68,
        "explanation": "Direct contradiction between EXTENDS_METHOD and REFUTES_CLAIM.",
    }

    transport = _ScriptedTransport(
        {
            small_url: [_chat(contradictory_extract)],
            large_url: [_chat(arbitration_escalate, thinking="Weighing both claims carefully.")],
        }
    )
    checkpoints = InMemoryCheckpointStore()
    agent = _make_agent(store, transport, checkpoints)

    paused = await agent.ingest(
        IngestionJob(
            job_id="job-conflict",
            paper_id="p_cal_refutes",
            title="Causal GNN Refutation",
            raw_text="# Abstract\nCAL refutes GNNExplainer.",
        )
    )
    assert paused.status == IngestionStatus.AWAITING_HITL
    assert len(paused.pending_hitl_items) == 1
    assert paused.pending_hitl_items[0].kind == "claim_conflict"
    # Verify Qwen3-30B-A3B was called for arbitration
    assert any(url == large_url for url, _ in transport.calls)
    # Contradictory edge must NOT be committed before human approval
    refute_id = "causal_gnn::REFUTES_CLAIM::gnn_exp"
    assert refute_id not in store.edges

    # Resume from checkpoint with human approval
    resumed = await agent.resume_after_hitl(
        "job-conflict",
        decisions=[
            HITLDecision(
                item_id=paused.pending_hitl_items[0].item_id,
                approved=True,
                reviewer_note="Verified refutation in Section 4.",
            )
        ],
    )
    assert resumed.status == IngestionStatus.COMMITTED
    assert refute_id in store.edges

    # Reversible HITL rollback removes the newly committed refutation edge cleanly
    undone = agent.rollback_last_commit()
    assert len(undone) > 0
    assert refute_id not in store.edges


@pytest.mark.unit
@pytest.mark.asyncio
async def test_stream_worker_routes_unrecoverable_jobs_to_dlq() -> None:
    cfg = ServingConfig()
    transport = _ScriptedTransport({cfg.small_model.base_url: []})
    store = InMemoryGraphStore()
    checkpoints = InMemoryCheckpointStore()
    agent = _make_agent(store, transport, checkpoints)

    queue = InMemoryStreamQueue()
    worker = IngestionStreamWorker(queue=queue, agent=agent)
    # Job with neither raw_text nor source_path fails in ParseStage -> routed to DLQ
    await queue.enqueue(IngestionJob(job_id="job-bad", paper_id="p_bad", title="Empty Job"))
    states = await worker.process_once()

    assert states[0].status == IngestionStatus.FAILED
    assert len(queue.dlq_entries) == 1
    assert queue.dlq_entries[0][0].job.job_id == "job-bad"


@pytest.mark.unit
def test_golden_30_paper_corpus_topology_and_benchmark_integrity() -> None:
    corpus = build_golden_30_paper_corpus()
    assert len(corpus) == 30
    by_domain = {d: sum(1 for p in corpus if p.domain == d) for d in Domain}
    assert by_domain[Domain.MECHANISTIC_INTERPRETABILITY] == 10
    assert by_domain[Domain.GRAPH_ML] == 10
    assert by_domain[Domain.CAUSAL_AI] == 10

    store = InMemoryGraphStore()
    cmd_mgr = CommandManager(lambda: InMemoryUnitOfWork(store))
    analysis = seed_golden_corpus(
        uow_factory=lambda: InMemoryUnitOfWork(store),
        command_manager=cmd_mgr,
    )

    assert len(store.nodes) >= 30
    assert len(store.edges) >= 30
    assert analysis.component_count == 1
    assert len(analysis.cross_domain_edge_ids) >= 5
    assert len(analysis.articulation_node_ids) >= 3
    assert "causal_abstraction" in analysis.articulation_node_ids

    # Every Golden Multi-Hop Question must reference valid canonical IDs in the seeded graph.
    for q in GOLDEN_MULTIHOP_QUESTIONS:
        for eid in q.expected_entity_ids:
            assert eid in store.nodes, f"Missing expected entity {eid!r} for {q.question_id}"


@pytest.mark.unit
def test_track5_entity_resolution_threshold_sweep() -> None:
    xgrammar_results = run_track5_entity_resolution_sweep(
        thresholds=(0.78, 0.85, 0.92),
        decoding_mode="xgrammar",
        raw_prompt_schema_failure_rate=0.0,
    )
    raw_results = run_track5_entity_resolution_sweep(
        thresholds=(0.78, 0.85, 0.92),
        decoding_mode="raw_prompting",
        raw_prompt_schema_failure_rate=0.12,
    )

    assert [r.threshold_tau for r in xgrammar_results] == [0.78, 0.85, 0.92]
    for xg, rw in zip(xgrammar_results, raw_results, strict=True):
        assert 0.0 <= xg.entity_precision <= 1.0
        assert 0.0 <= xg.entity_recall <= 1.0
        assert 0.0 <= xg.duplicate_node_rate <= 1.0
        assert xg.guardrail_fnr <= rw.guardrail_fnr
