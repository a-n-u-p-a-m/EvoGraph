"""Layer 1 unit tests for vLLM serving specs, xgrammar schemas, and Small/Large Cascade."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from evograph.config import ModelEndpointConfig, ServingConfig
from evograph.graph.circuit_breaker import CircuitBreaker
from evograph.serving.client import (
    CascadeRouterClient,
    LLMMessage,
    LLMRequest,
    ServingRole,
    TransientServingError,
    VLLMModelClient,
    extract_thinking_trace,
)
from evograph.serving.schemas import (
    READ_ONLY_CYPHER_GRAMMAR,
    STATIC_GRAPH_SCHEMA_PREFIX,
    ClaimConflictArbitration,
    QueryComplexityRoute,
    TaskRouteKind,
    TripletExtractionOutput,
    build_prefix_cached_system_prompt,
    build_vllm_guided_decoding_extra_body,
)
from evograph.serving.vllm_launch import (
    VLLMServerSpec,
    build_track4_sweep_configs,
    build_vllm_serve_args,
    default_large_server_spec,
    default_small_server_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _MockVLLMTransport:
    """Deterministic async transport recording payloads and serving scripted responses."""

    def __init__(
        self,
        responses_by_url: dict[str, list[dict[str, Any] | Exception]] | None = None,
        stream_chunks: list[str] | None = None,
        clock_steps: list[float] | None = None,
    ) -> None:
        self.responses_by_url = responses_by_url or {}
        self.stream_chunks = stream_chunks or []
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._clock_steps = clock_steps

    async def chat_completion(
        self,
        base_url: str,
        payload: dict[str, Any],
        timeout_seconds: float,
    ) -> dict[str, Any]:
        self.calls.append((base_url, payload))
        queue = self.responses_by_url[base_url]
        nxt = queue.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    async def stream_chat_completion(
        self,
        base_url: str,
        payload: dict[str, Any],
        timeout_seconds: float,
    ) -> AsyncIterator[str]:
        self.calls.append((base_url, payload))
        for chunk in self.stream_chunks:
            yield chunk


def _make_chat_resp(content: str, prompt_tokens: int = 120, completion_tokens: int = 40) -> dict:
    return {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        },
    }


@pytest.mark.unit
def test_prefix_cached_system_prompt_keeps_identical_static_prefix() -> None:
    p1 = build_prefix_cached_system_prompt("Extract evolutionary triplets.")
    p2 = build_prefix_cached_system_prompt("Generate 1-hop read-only Cypher.")

    assert p1.startswith(STATIC_GRAPH_SCHEMA_PREFIX)
    assert p2.startswith(STATIC_GRAPH_SCHEMA_PREFIX)
    assert p1[: len(STATIC_GRAPH_SCHEMA_PREFIX)] == p2[: len(STATIC_GRAPH_SCHEMA_PREFIX)]


@pytest.mark.unit
def test_xgrammar_extra_body_and_thinking_toggle() -> None:
    json_body = build_vllm_guided_decoding_extra_body(
        response_schema=TripletExtractionOutput,
        thinking_mode=False,
    )
    assert json_body["guided_decoding_backend"] == "xgrammar"
    assert json_body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "properties" in json_body["guided_json"]

    grammar_body = build_vllm_guided_decoding_extra_body(
        guided_grammar=READ_ONLY_CYPHER_GRAMMAR,
        thinking_mode=True,
    )
    assert grammar_body["guided_grammar"] == READ_ONLY_CYPHER_GRAMMAR
    assert grammar_body["chat_template_kwargs"] == {"enable_thinking": True}

    with pytest.raises(ValueError, match="not both"):
        build_vllm_guided_decoding_extra_body(
            response_schema=TripletExtractionOutput,
            guided_grammar=READ_ONLY_CYPHER_GRAMMAR,
        )


@pytest.mark.unit
def test_vllm_serve_args_and_track4_sweep_configs() -> None:
    small_args = build_vllm_serve_args(default_small_server_spec(enable_lora=True))
    assert "--enable-prefix-caching" in small_args
    assert "--guided-decoding-backend" in small_args
    assert "xgrammar" in small_args
    assert "--enable-lora" in small_args
    assert "--speculative-config" in small_args

    large_args = build_vllm_serve_args(default_large_server_spec())
    assert "Qwen/Qwen3-30B-A3B" in large_args
    assert "fp8" in large_args

    sweeps = build_track4_sweep_configs()
    assert len(sweeps) == 5
    assert sweeps["baseline_no_apc_fp16_no_spec"].enable_prefix_caching is False
    assert sweeps["apc_on_fp8_ngram_multi_lora"].enable_lora is True
    multi_lora_args = build_vllm_serve_args(sweeps["apc_on_fp8_ngram_multi_lora"])
    assert "--lora-modules" in multi_lora_args
    assert "mech_interp=/adapters/mech_interp" in multi_lora_args

    with pytest.raises(ValueError, match="draft_model"):
        VLLMServerSpec(model="Qwen/Qwen3-4B", speculative_method="draft")

    gpu_overlay = yaml.safe_load(
        (REPO_ROOT / "infra" / "serving" / "vllm-compose.gpu.yml").read_text(encoding="utf-8")
    )
    assert {"vllm-small", "vllm-large"}.issubset(gpu_overlay["services"].keys())


@pytest.mark.unit
def test_extract_thinking_trace_separates_reasoning_from_json() -> None:
    raw = '<think>Compare claim A vs B.</think>\n{"verdict":"refutes","confidence":0.91}'
    cleaned, trace = extract_thinking_trace(raw)
    assert trace == "Compare claim A vs B."
    assert json.loads(cleaned)["verdict"] == "refutes"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cascade_fast_path_and_direct_large_routing() -> None:
    cfg = ServingConfig()
    small_url = cfg.small_model.base_url
    large_url = cfg.large_model.base_url

    fast_json = json.dumps(
        {
            "complexity": "simple_1hop",
            "estimated_hops": 1,
            "target_domains": ["mechanistic_interpretability"],
            "use_large_model": False,
            "confidence": 0.92,
        }
    )
    conflict_json = "<think>Analyzing CAL vs GNNExplainer evidence.</think>\n" + json.dumps(
        {
            "verdict": "refutes",
            "winning_relation": "REFUTES_CLAIM",
            "confidence": 0.95,
            "explanation": "CAL refutes GNNExplainer's spurious correlation assumption.",
        }
    )

    transport = _MockVLLMTransport(
        {
            small_url: [_make_chat_resp(fast_json)],
            large_url: [_make_chat_resp(conflict_json)],
        }
    )
    cascade = CascadeRouterClient.from_config(cfg, transport=transport)

    # 1. Fast-path routing stays on Qwen3-4B with Multi-LoRA adapter.
    fast_resp = await cascade.generate(
        LLMRequest(
            messages=[LLMMessage(role="user", content="What extends Circuits?")],
            task_kind=TaskRouteKind.ROUTING,
            response_schema=QueryComplexityRoute,
            lora_adapter="mech_interp",
        )
    )
    assert fast_resp.role == ServingRole.SMALL_FAST
    assert fast_resp.model_used == "mech_interp"
    assert fast_resp.escalated is False
    assert isinstance(fast_resp.parsed_output, QueryComplexityRoute)

    # 2. Conflict arbitration routes directly to Qwen3-30B-A3B (Thinking mode).
    large_resp = await cascade.generate(
        LLMRequest(
            messages=[LLMMessage(role="user", content="Arbitrate GNNExplainer vs CAL.")],
            task_kind=TaskRouteKind.CONFLICT_ARBITRATION,
            response_schema=ClaimConflictArbitration,
        )
    )
    assert large_resp.role == ServingRole.LARGE_REASONING
    assert large_resp.thinking_trace == "Analyzing CAL vs GNNExplainer evidence."
    assert isinstance(large_resp.parsed_output, ClaimConflictArbitration)
    assert large_resp.parsed_output.verdict == "refutes"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cascade_auto_escalates_on_low_confidence_or_schema_failure() -> None:
    cfg = ServingConfig()
    small_url = cfg.small_model.base_url
    large_url = cfg.large_model.base_url

    low_conf = json.dumps(
        {
            "complexity": "cross_domain_bridge",
            "estimated_hops": 3,
            "target_domains": ["mechanistic_interpretability", "causal_ai"],
            "use_large_model": True,
            "confidence": 0.42,
        }
    )
    high_conf = json.dumps(
        {
            "complexity": "cross_domain_bridge",
            "estimated_hops": 3,
            "target_domains": ["mechanistic_interpretability", "causal_ai"],
            "use_large_model": True,
            "confidence": 0.94,
        }
    )

    transport = _MockVLLMTransport(
        {
            small_url: [
                _make_chat_resp(low_conf),
                _make_chat_resp("{truncated json"),
            ],
            large_url: [
                _make_chat_resp(high_conf),
                _make_chat_resp(high_conf),
            ],
        }
    )
    cascade = CascadeRouterClient.from_config(cfg, transport=transport)

    # Escalation 1: low confidence from Qwen3-4B -> Qwen3-30B-A3B
    r1 = await cascade.generate(
        LLMRequest(
            messages=[LLMMessage(role="user", content="Bridge Activation Patching to Do-Calculus")],
            task_kind=TaskRouteKind.ROUTING,
            response_schema=QueryComplexityRoute,
            min_confidence_for_fast_path=0.70,
        )
    )
    assert r1.escalated is True
    assert r1.role == ServingRole.LARGE_REASONING
    assert r1.escalation_reason is not None and "low_confidence" in r1.escalation_reason

    # Escalation 2: truncated/malformed JSON from Qwen3-4B -> Qwen3-30B-A3B
    r2 = await cascade.generate(
        LLMRequest(
            messages=[LLMMessage(role="user", content="Route query")],
            task_kind=TaskRouteKind.ROUTING,
            response_schema=QueryComplexityRoute,
        )
    )
    assert r2.escalated is True
    assert r2.escalation_reason == "small_model_error:StructuredOutputError"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_vllm_client_retries_429_and_measures_streaming_ttft_tpot() -> None:
    endpoint = ModelEndpointConfig(
        name="Qwen/Qwen3-4B",
        base_url="http://localhost:8001/v1",
        thinking_mode=False,
    )
    transport = _MockVLLMTransport(
        responses_by_url={
            endpoint.base_url: [
                TransientServingError("HTTP 429 rate limited"),
                _make_chat_resp("Recovered after retry", completion_tokens=10),
            ]
        },
        stream_chunks=["Causal ", "Abstraction ", "bridges ", "MI."],
    )

    # Deterministic monotonic clock advancing per call: start=0.0, first_chunk=0.05s, end=0.14s
    timestamps = iter([0.0, 0.05, 0.14])
    client = VLLMModelClient(
        endpoint=endpoint,
        role=ServingRole.SMALL_FAST,
        transport=transport,
        circuit_breaker=CircuitBreaker(name="test-cb", failure_threshold=3),
        max_retries=2,
        backoff_base_seconds=0.0,
        clock=lambda: next(timestamps, 0.2),
    )

    # 1. Retry succeeds after transient 429
    resp = await client.complete(
        LLMRequest(
            messages=[LLMMessage(role="user", content="Ping")],
            task_kind=TaskRouteKind.ROUTING,
        )
    )
    assert resp.content == "Recovered after retry"
    assert len(transport.calls) == 2

    # 2. Streaming TTFT and TPOT telemetry
    stream_times = iter([1.0, 1.05, 1.14])
    stream_client = VLLMModelClient(
        endpoint=endpoint,
        role=ServingRole.SMALL_FAST,
        transport=transport,
        clock=lambda: next(stream_times),
    )
    chunks, stream_resp = await stream_client.stream_complete(
        LLMRequest(
            messages=[LLMMessage(role="user", content="Stream test")],
            task_kind=TaskRouteKind.ROUTING,
        )
    )
    assert chunks == ["Causal ", "Abstraction ", "bridges ", "MI."]
    assert stream_resp.content == "Causal Abstraction bridges MI."
    assert stream_resp.ttft_ms == pytest.approx(50.0, abs=1e-3)
    assert stream_resp.total_latency_ms == pytest.approx(140.0, abs=1e-3)
    assert stream_resp.tpot_ms == pytest.approx(30.0, abs=1e-3)
