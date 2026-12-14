"""Async vLLM serving client and Small/Large Cascade router with circuit-breaker resilience."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator, Callable
from enum import StrEnum
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evograph.config import ModelEndpointConfig, ServingConfig
from evograph.graph.circuit_breaker import CircuitBreaker, CircuitBreakerOpenError
from evograph.serving.schemas import (
    TaskRouteKind,
    build_vllm_guided_decoding_extra_body,
)

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)

_DIRECT_LARGE_TASKS: frozenset[TaskRouteKind] = frozenset(
    {
        TaskRouteKind.CROSS_DOMAIN_SYNTHESIS,
        TaskRouteKind.CONFLICT_ARBITRATION,
    }
)


class ServingRole(StrEnum):
    SMALL_FAST = "small_fast"
    LARGE_REASONING = "large_reasoning"


class TransientServingError(RuntimeError):
    """Retryable upstream vLLM error (HTTP 429, 5xx, network/timeout)."""


class StructuredOutputError(ValueError):
    """Raised when model output violates the expected Pydantic/xgrammar schema."""


class LLMMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class LLMRequest(BaseModel):
    """Unified inference request consumed by VLLMModelClient and CascadeRouterClient."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    messages: list[LLMMessage] = Field(..., min_length=1)
    task_kind: TaskRouteKind
    response_schema: type[BaseModel] | None = None
    guided_grammar: str | None = None
    lora_adapter: str | None = None
    max_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    min_confidence_for_fast_path: float = Field(default=0.70, ge=0.0, le=1.0)


class LLMResponse(BaseModel):
    """Structured inference response capturing latency, token, and cascade telemetry."""

    content: str
    thinking_trace: str | None = None
    model_used: str
    role: ServingRole
    lora_adapter: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft_ms: float = 0.0
    total_latency_ms: float = 0.0
    tpot_ms: float = 0.0
    escalated: bool = False
    escalation_reason: str | None = None
    parsed_output: Any = None


def extract_thinking_trace(raw_text: str) -> tuple[str, str | None]:
    """Separate Qwen3 `<think>...</think>` reasoning blocks from final answer/JSON."""
    matches = _THINK_BLOCK_RE.findall(raw_text)
    if not matches:
        return raw_text.strip(), None
    trace = "\n".join(m.strip() for m in matches if m.strip())
    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    return cleaned, trace or None


class LLMTransport(Protocol):
    """Async transport abstraction enabling deterministic offline testing and chaos injection."""

    async def chat_completion(
        self,
        base_url: str,
        payload: dict[str, Any],
        timeout_seconds: float,
    ) -> dict[str, Any]: ...

    def stream_chat_completion(
        self,
        base_url: str,
        payload: dict[str, Any],
        timeout_seconds: float,
    ) -> AsyncIterator[str]: ...


class HttpxVLLMTransport:
    """Production async HTTP transport targeting vLLM's OpenAI-compatible REST/SSE API."""

    def __init__(self, api_key: str = "EMPTY") -> None:
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    async def chat_completion(
        self,
        base_url: str,
        payload: dict[str, Any],
        timeout_seconds: float,
    ) -> dict[str, Any]:
        url = f"{base_url.rstrip('/')}/chat/completions"
        try:
            async with httpx.AsyncClient(timeout=timeout_seconds) as client:
                resp = await client.post(url, json=payload, headers=self._headers)
        except httpx.HTTPError as exc:
            raise TransientServingError(f"vLLM transport error calling {url}: {exc}") from exc

        if resp.status_code == 429 or resp.status_code >= 500:
            raise TransientServingError(
                f"vLLM transient HTTP {resp.status_code} from {url}: {resp.text[:200]}"
            )
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        return data

    async def stream_chat_completion(
        self,
        base_url: str,
        payload: dict[str, Any],
        timeout_seconds: float,
    ) -> AsyncIterator[str]:
        url = f"{base_url.rstrip('/')}/chat/completions"
        stream_payload = {**payload, "stream": True}
        try:
            async with (
                httpx.AsyncClient(timeout=timeout_seconds) as client,
                client.stream("POST", url, json=stream_payload, headers=self._headers) as resp,
            ):
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise TransientServingError(f"vLLM stream transient HTTP {resp.status_code}")
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    chunk_str = line[len("data: ") :].strip()
                    if chunk_str == "[DONE]":
                        break
                    chunk = json.loads(chunk_str)
                    delta = chunk.get("choices", [{}])[0].get("delta", {}).get("content")
                    if delta:
                        yield str(delta)
        except httpx.HTTPError as exc:
            raise TransientServingError(f"vLLM stream error calling {url}: {exc}") from exc


class VLLMModelClient:
    """Single-model async vLLM client with xgrammar payloads, retries, and Circuit Breaker."""

    def __init__(
        self,
        endpoint: ModelEndpointConfig,
        role: ServingRole,
        transport: LLMTransport,
        *,
        enable_guided_decoding: bool = True,
        circuit_breaker: CircuitBreaker | None = None,
        max_retries: int = 2,
        backoff_base_seconds: float = 0.2,
        timeout_seconds: float = 45.0,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.endpoint = endpoint
        self.role = role
        self._transport = transport
        self._enable_guided_decoding = enable_guided_decoding
        self.circuit_breaker = circuit_breaker or CircuitBreaker(
            name=f"vllm-{role.value}",
            failure_threshold=4,
            recovery_timeout_seconds=30.0,
        )
        self._max_retries = max_retries
        self._backoff_base_seconds = backoff_base_seconds
        self._timeout_seconds = timeout_seconds
        self._clock = clock

    def build_payload(self, request: LLMRequest) -> dict[str, Any]:
        """Build an OpenAI-compatible vLLM chat completion payload with xgrammar & Multi-LoRA."""
        # In vLLM Multi-LoRA serving, selecting an adapter uses the adapter name as `model`.
        model_id = request.lora_adapter or self.endpoint.name
        extra_body = build_vllm_guided_decoding_extra_body(
            response_schema=request.response_schema,
            guided_grammar=request.guided_grammar,
            thinking_mode=self.endpoint.thinking_mode,
            enable_guided_decoding=self._enable_guided_decoding,
        )
        messages = [m.model_dump() for m in request.messages]
        if (
            not self.endpoint.thinking_mode
            and not self._enable_guided_decoding
            and "qwen3" in model_id.lower()
            and messages
            and messages[-1].get("role") == "user"
            and "/no_think" not in str(messages[-1].get("content", ""))
        ):
            messages[-1] = {
                **messages[-1],
                "content": f"{messages[-1]['content']}\n/no_think",
            }
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "max_tokens": request.max_tokens or self.endpoint.max_tokens,
            "temperature": (
                self.endpoint.temperature if request.temperature is None else request.temperature
            ),
            **extra_body,
        }
        return payload

    async def complete(self, request: LLMRequest) -> LLMResponse:
        """Execute a completion request with circuit breaker + transient retry backoff."""
        payload = self.build_payload(request)
        start = self._clock()
        raw_response: dict[str, Any] | None = None

        for attempt in range(self._max_retries + 1):
            try:
                raw_response = await self.circuit_breaker.call_async(
                    self._transport.chat_completion,
                    self.endpoint.base_url,
                    payload,
                    self._timeout_seconds,
                )
                break
            except CircuitBreakerOpenError:
                raise
            except TransientServingError:
                if attempt >= self._max_retries:
                    raise
                await asyncio.sleep(self._backoff_base_seconds * (2**attempt))

        elapsed_ms = max(0.0, (self._clock() - start) * 1000.0)
        assert raw_response is not None
        raw_text = str(raw_response["choices"][0]["message"]["content"])
        usage = raw_response.get("usage", {})
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))

        cleaned_text, thinking_trace = extract_thinking_trace(raw_text)
        parsed_output: Any = None
        if request.response_schema is not None:
            try:
                parsed_output = request.response_schema.model_validate_json(cleaned_text)
            except (ValidationError, ValueError) as exc:
                raise StructuredOutputError(
                    f"Output from {self.endpoint.name} failed schema "
                    f"{request.response_schema.__name__}: {exc}"
                ) from exc

        tpot_ms = elapsed_ms / max(completion_tokens, 1)
        return LLMResponse(
            content=cleaned_text,
            thinking_trace=thinking_trace,
            model_used=payload["model"],
            role=self.role,
            lora_adapter=request.lora_adapter,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            ttft_ms=elapsed_ms,
            total_latency_ms=elapsed_ms,
            tpot_ms=tpot_ms,
            parsed_output=parsed_output,
        )

    async def stream_complete(
        self,
        request: LLMRequest,
    ) -> tuple[list[str], LLMResponse]:
        """Consume streamed chunks and measure real TTFT and TPOT/ITL telemetry."""
        payload = self.build_payload(request)
        start = self._clock()
        first_token_at: float | None = None
        chunks: list[str] = []

        async def _collect() -> None:
            nonlocal first_token_at
            async for chunk in self._transport.stream_chat_completion(
                self.endpoint.base_url,
                payload,
                self._timeout_seconds,
            ):
                if first_token_at is None:
                    first_token_at = self._clock()
                chunks.append(chunk)

        await self.circuit_breaker.call_async(_collect)
        end = self._clock()

        total_ms = max(0.0, (end - start) * 1000.0)
        ttft_ms = total_ms if first_token_at is None else max(0.0, (first_token_at - start) * 1000)
        decode_ms = max(0.0, total_ms - ttft_ms)
        tpot_ms = decode_ms / max(len(chunks) - 1, 1) if len(chunks) > 1 else 0.0

        raw_text = "".join(chunks)
        cleaned, trace = extract_thinking_trace(raw_text)
        response = LLMResponse(
            content=cleaned,
            thinking_trace=trace,
            model_used=payload["model"],
            role=self.role,
            lora_adapter=request.lora_adapter,
            completion_tokens=len(chunks),
            ttft_ms=ttft_ms,
            total_latency_ms=total_ms,
            tpot_ms=tpot_ms,
        )
        return chunks, response

    async def stream_tokens(self, request: LLMRequest) -> AsyncIterator[str]:
        """Yield raw text deltas directly from the underlying OpenAI-compatible SSE stream."""
        payload = self.build_payload(request)
        async for chunk in self._transport.stream_chat_completion(
            self.endpoint.base_url,
            payload,
            self._timeout_seconds,
        ):
            yield chunk


class CascadeRouterClient:
    """Small/Large Cascade routing Qwen3-4B (fast path) with Qwen3-30B-A3B fallback escalation."""

    def __init__(
        self,
        small_client: VLLMModelClient,
        large_client: VLLMModelClient,
    ) -> None:
        self.small_client = small_client
        self.large_client = large_client

    @classmethod
    def from_config(
        cls,
        config: ServingConfig,
        transport: LLMTransport | None = None,
    ) -> CascadeRouterClient:
        effective_transport = transport or HttpxVLLMTransport()
        small = VLLMModelClient(
            endpoint=config.small_model,
            role=ServingRole.SMALL_FAST,
            transport=effective_transport,
            enable_guided_decoding=config.enable_guided_decoding,
        )
        large = VLLMModelClient(
            endpoint=config.large_model,
            role=ServingRole.LARGE_REASONING,
            transport=effective_transport,
            enable_guided_decoding=config.enable_guided_decoding,
        )
        return cls(small_client=small, large_client=large)

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Route request to Qwen3-4B or Qwen3-30B-A3B with automatic escalation on failure."""
        if request.task_kind in _DIRECT_LARGE_TASKS:
            # Strip small-model LoRA adapter when invoking the large MoE reasoning tier.
            large_req = request.model_copy(update={"lora_adapter": None})
            return await self.large_client.complete(large_req)

        try:
            fast_response = await self.small_client.complete(request)
        except (StructuredOutputError, CircuitBreakerOpenError, TransientServingError) as exc:
            large_req = request.model_copy(update={"lora_adapter": None})
            escalated = await self.large_client.complete(large_req)
            escalated.escalated = True
            escalated.escalation_reason = f"small_model_error:{type(exc).__name__}"
            return escalated

        confidence = getattr(fast_response.parsed_output, "confidence", None)
        if (
            isinstance(confidence, (int, float))
            and confidence < request.min_confidence_for_fast_path
        ):
            large_req = request.model_copy(update={"lora_adapter": None})
            escalated = await self.large_client.complete(large_req)
            escalated.escalated = True
            escalated.escalation_reason = (
                f"low_confidence:{confidence:.2f}<{request.min_confidence_for_fast_path:.2f}"
            )
            return escalated

        return fast_response

    async def stream_tokens(self, request: LLMRequest) -> AsyncIterator[str]:
        """Stream live tokens from the routed tier (small_fast or large_reasoning)."""
        client = (
            self.large_client if request.task_kind in _DIRECT_LARGE_TASKS else self.small_client
        )
        req = (
            request.model_copy(update={"lora_adapter": None})
            if client is self.large_client
            else request
        )
        async for delta in client.stream_tokens(req):
            yield delta
