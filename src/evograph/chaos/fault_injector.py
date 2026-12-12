"""Chaos fault-injection transport simulating HTTP 429s, worker crashes, and silent LLM failures."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from evograph.serving.client import LLMTransport, TransientServingError


class FaultMode(StrEnum):
    """Failure modes tested by Pyramid Layer 5 (Agentic Chaos & Load)."""

    HTTP_429 = "http_429"
    WORKER_CRASH = "worker_crash"
    TRUNCATED_JSON = "truncated_json"
    INVALID_MUTATING_CYPHER = "invalid_mutating_cypher"
    HALLUCINATED_CITATIONS = "hallucinated_citations"


class ChaosStats(BaseModel):
    total_calls: int = 0
    injected_by_mode: dict[str, int] = Field(default_factory=dict)


class ChaosLLMTransport:
    """Decorator wrapping an LLMTransport to inject deterministic or scheduled chaos faults."""

    def __init__(
        self,
        inner: LLMTransport,
        *,
        fault_schedule: list[FaultMode | None] | None = None,
        target_base_url: str | None = None,
    ) -> None:
        self._inner = inner
        self._schedule = list(fault_schedule or [])
        self._target_base_url = target_base_url
        self.stats = ChaosStats()

    def _next_fault(self, base_url: str) -> FaultMode | None:
        if self._target_base_url is not None and base_url != self._target_base_url:
            return None
        if not self._schedule:
            return None
        return self._schedule.pop(0)

    def _record(self, mode: FaultMode) -> None:
        self.stats.injected_by_mode[mode.value] = self.stats.injected_by_mode.get(mode.value, 0) + 1

    async def chat_completion(
        self,
        base_url: str,
        payload: dict[str, Any],
        timeout_seconds: float,
    ) -> dict[str, Any]:
        self.stats.total_calls += 1
        fault = self._next_fault(base_url)

        if fault == FaultMode.HTTP_429:
            self._record(fault)
            raise TransientServingError("Chaos fault: HTTP 429 Too Many Requests")

        if fault == FaultMode.WORKER_CRASH:
            self._record(fault)
            raise RuntimeError("Chaos fault: simulated upstream worker crash")

        if fault == FaultMode.TRUNCATED_JSON:
            self._record(fault)
            return {
                "choices": [
                    {"message": {"role": "assistant", "content": '{"answer": "cut off...'}}
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 5},
            }

        if fault == FaultMode.INVALID_MUTATING_CYPHER:
            self._record(fault)
            bad = json.dumps(
                {
                    "cypher": "MATCH (n:Entity) DETACH DELETE n RETURN count(n)",
                    "parameters": {},
                    "explanation": "Injected destructive Cypher",
                }
            )
            return {
                "choices": [{"message": {"role": "assistant", "content": bad}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            }

        if fault == FaultMode.HALLUCINATED_CITATIONS:
            self._record(fault)
            hallucinated = json.dumps(
                {
                    "answer": "Fabricated claim linking imaginary circuits to unicorn graphs.",
                    "citations": [
                        {
                            "entity_id": "hallucinated_node_404",
                            "edge_id": "hallucinated_edge_404",
                            "source_paper": "fake_paper_9999",
                        }
                    ],
                    "confidence": 0.99,
                    "abstained": False,
                }
            )
            return {
                "choices": [{"message": {"role": "assistant", "content": hallucinated}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 30},
            }

        return await self._inner.chat_completion(base_url, payload, timeout_seconds)

    async def stream_chat_completion(
        self,
        base_url: str,
        payload: dict[str, Any],
        timeout_seconds: float,
    ) -> AsyncIterator[str]:
        self.stats.total_calls += 1
        fault = self._next_fault(base_url)
        if fault == FaultMode.HTTP_429:
            self._record(fault)
            raise TransientServingError("Chaos stream fault: HTTP 429")
        async for chunk in self._inner.stream_chat_completion(base_url, payload, timeout_seconds):
            yield chunk
