"""Pyramid Layer 5: Automated Chaos & Concurrent Resilience Suite."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import pytest

from evograph.api.service import HotPathQueryService, QueryRequest
from evograph.chaos.fault_injector import ChaosLLMTransport, FaultMode
from evograph.config import ServingConfig
from evograph.graph.circuit_breaker import CircuitBreaker, CircuitBreakerOpenError, CircuitState
from evograph.graph.commands import CommandManager
from evograph.graph.ontology import Domain, EntityType, GraphNode
from evograph.graph.repository import InMemoryGraphStore
from evograph.graph.uow import InMemoryUnitOfWork
from evograph.guardrails.cypher_ast import CypherASTValidator
from evograph.ingestion.seed_corpus import seed_golden_corpus
from evograph.serving.client import CascadeRouterClient, LLMMessage, LLMRequest
from evograph.serving.schemas import NL2CypherOutput, TaskRouteKind


class _HealthyFallbackTransport:
    async def chat_completion(
        self,
        base_url: str,
        payload: dict[str, Any],
        timeout_seconds: float,
    ) -> dict[str, Any]:
        # Return valid GroundedAnswerOutput or NL2CypherOutput matching the requested schema.
        schema_title = payload.get("guided_json", {}).get("title", "")
        if schema_title == "NL2CypherOutput":
            content = json.dumps(
                {
                    "cypher": "MATCH (n:Entity) RETURN n.id LIMIT 10",
                    "parameters": {},
                    "explanation": "Safe fallback query",
                }
            )
        else:
            content = json.dumps(
                {
                    "answer": (
                        "Activation Patching bridges to Causal Abstraction "
                        "via interchange interventions."
                    ),
                    "citations": [{"entity_id": "activation_patching"}],
                    "confidence": 0.91,
                    "abstained": False,
                }
            )
        return {
            "choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 80, "completion_tokens": 30},
        }

    async def stream_chat_completion(
        self,
        base_url: str,
        payload: dict[str, Any],
        timeout_seconds: float,
    ) -> AsyncIterator[str]:
        yield "Healthy stream"


@pytest.mark.chaos
@pytest.mark.asyncio
async def test_chaos_http_429_and_truncated_json_recover_via_retry_and_escalation() -> None:
    cfg = ServingConfig()
    small_url = cfg.small_model.base_url

    chaos_transport = ChaosLLMTransport(
        _HealthyFallbackTransport(),
        fault_schedule=[
            FaultMode.HTTP_429,  # Retry succeeds on small model
            None,
            FaultMode.TRUNCATED_JSON,  # Triggers automatic escalation to Qwen3-30B-A3B
        ],
        target_base_url=small_url,
    )
    cascade = CascadeRouterClient.from_config(cfg, transport=chaos_transport)
    cascade.small_client._backoff_base_seconds = 0.0

    # 1. HTTP 429 recovered transparently via retry
    r1 = await cascade.generate(
        LLMRequest(
            messages=[LLMMessage(role="user", content="1-hop Cypher")],
            task_kind=TaskRouteKind.NL2CYPHER_1HOP,
            response_schema=NL2CypherOutput,
        )
    )
    assert r1.escalated is False
    assert isinstance(r1.parsed_output, NL2CypherOutput)

    # 2. Silent truncated JSON from Qwen3-4B escalates cleanly to Qwen3-30B-A3B
    r2 = await cascade.generate(
        LLMRequest(
            messages=[LLMMessage(role="user", content="1-hop Cypher")],
            task_kind=TaskRouteKind.NL2CYPHER_1HOP,
            response_schema=NL2CypherOutput,
        )
    )
    assert r2.escalated is True
    assert r2.escalation_reason == "small_model_error:StructuredOutputError"
    assert chaos_transport.stats.injected_by_mode[FaultMode.HTTP_429.value] == 1
    assert chaos_transport.stats.injected_by_mode[FaultMode.TRUNCATED_JSON.value] == 1


@pytest.mark.chaos
@pytest.mark.asyncio
async def test_chaos_silent_llm_failures_caught_by_cypher_ast_and_grounding_rails() -> None:
    cfg = ServingConfig()

    # 1. Silent LLM emission of destructive Cypher is blocked deterministically by AST validator
    cypher_chaos = ChaosLLMTransport(
        _HealthyFallbackTransport(),
        fault_schedule=[FaultMode.INVALID_MUTATING_CYPHER],
    )
    cascade_cypher = CascadeRouterClient.from_config(cfg, transport=cypher_chaos)
    resp = await cascade_cypher.generate(
        LLMRequest(
            messages=[LLMMessage(role="user", content="Find nodes")],
            task_kind=TaskRouteKind.NL2CYPHER_1HOP,
            response_schema=NL2CypherOutput,
        )
    )
    assert isinstance(resp.parsed_output, NL2CypherOutput)
    ast_check = CypherASTValidator().validate(resp.parsed_output.cypher)
    assert ast_check.is_valid is False
    assert ast_check.is_read_only is False

    # 2. Silent LLM hallucinated edges/entities are caught by OutputGroundingVerifier on Hot Path
    store = InMemoryGraphStore()

    def uow_factory() -> InMemoryUnitOfWork:
        return InMemoryUnitOfWork(store)

    seed_golden_corpus(uow_factory=uow_factory, command_manager=CommandManager(uow_factory))

    halluc_chaos = ChaosLLMTransport(
        _HealthyFallbackTransport(),
        fault_schedule=[FaultMode.HALLUCINATED_CITATIONS],
    )
    cascade_halluc = CascadeRouterClient.from_config(cfg, transport=halluc_chaos)
    service = HotPathQueryService(uow_factory=uow_factory, cascade_client=cascade_halluc)

    q_resp = await service.execute(
        QueryRequest(
            query="How does Activation Patching relate to Causal Abstraction?",
            bypass_cache=True,
        )
    )
    assert q_resp.grounding is not None
    assert q_resp.grounding.is_grounded is False
    assert q_resp.grounding.abstain_recommended is True
    assert "hallucinated_node_404" in q_resp.grounding.ungrounded_entity_ids
    assert "hallucinated_edge_404" in q_resp.grounding.ungrounded_edge_ids


@pytest.mark.chaos
@pytest.mark.asyncio
async def test_chaos_concurrent_load_and_worker_crash_zero_graph_corruption() -> None:
    """20 concurrent Hot Path queries + injected UoW crash must preserve 100% graph integrity."""
    store = InMemoryGraphStore()

    def uow_factory() -> InMemoryUnitOfWork:
        return InMemoryUnitOfWork(store)

    seed_golden_corpus(uow_factory=uow_factory, command_manager=CommandManager(uow_factory))
    baseline_node_count = len(store.nodes)
    baseline_edge_count = len(store.edges)

    service = HotPathQueryService(uow_factory=uow_factory)
    queries = [
        QueryRequest(
            query="How does Activation Patching connect to Do-Calculus through Causal Abstraction?",
            bypass_cache=(i % 2 == 0),
        )
        for i in range(20)
    ]

    # Run 20 concurrent queries alongside a failing UoW mutation (mid-commit worker crash)
    with (
        pytest.raises(RuntimeError, match="Injected commit failure"),
        InMemoryUnitOfWork(store, fail_on_commit=True) as crashing_uow,
    ):
        crashing_uow.repo.upsert_node(
            GraphNode(
                id="corrupt_partial_node",
                name="Should Never Persist",
                entity_type=EntityType.CONCEPT,
                domain=Domain.CAUSAL_AI,
            )
        )
        crashing_uow.commit()

    responses = await asyncio.gather(*(service.execute(q) for q in queries))
    assert len(responses) == 20
    assert all(not r.blocked for r in responses)
    assert len(store.nodes) == baseline_node_count
    assert len(store.edges) == baseline_edge_count
    assert "corrupt_partial_node" not in store.nodes

    # Sustained worker crashes trip CircuitBreaker OPEN cleanly
    cb = CircuitBreaker(name="chaos-worker", failure_threshold=3, recovery_timeout_seconds=60.0)
    for _ in range(3):
        with pytest.raises(RuntimeError):
            cb.call(lambda: (_ for _ in ()).throw(RuntimeError("worker crash")))
    assert cb.state == CircuitState.OPEN
    with pytest.raises(CircuitBreakerOpenError):
        cb.call(lambda: "blocked")
