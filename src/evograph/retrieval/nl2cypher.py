"""Self-healing NL2Cypher executor guarded by CypherASTValidator."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from evograph.guardrails.cypher_ast import CypherASTValidator
from evograph.serving.client import CascadeRouterClient, LLMMessage, LLMRequest
from evograph.serving.schemas import (
    NL2CypherOutput,
    TaskRouteKind,
    build_prefix_cached_system_prompt,
)


class NL2CypherExecutionResult(BaseModel):
    success: bool
    cypher: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    attempts: int = 0
    error: str | None = None


class SelfHealingNL2CypherExecutor:
    """Generates read-only Cypher via Qwen3-4B + xgrammar, validates AST, and retries on errors."""

    def __init__(
        self,
        *,
        cascade_client: CascadeRouterClient,
        query_runner: Callable[[str, dict[str, Any]], list[dict[str, Any]]],
        validator: CypherASTValidator | None = None,
        max_retries: int = 1,
    ) -> None:
        self._cascade = cascade_client
        self._runner = query_runner
        self._validator = validator or CypherASTValidator()
        self._max_retries = max_retries

    async def execute_question(self, question: str) -> NL2CypherExecutionResult:
        sys_prompt = build_prefix_cached_system_prompt(
            "Translate the user's research question into a strictly read-only parameterized "
            "Cypher query over :Entity nodes and evolutionary edges. Return NL2CypherOutput JSON."
        )
        feedback = ""
        last_error: str | None = None

        for attempt in range(1, self._max_retries + 2):
            user_prompt = (
                f"Question: {question}\n\n"
                + (f"Previous Cypher failed with error: {feedback}\nFix it." if feedback else "")
            ).strip()
            resp = await self._cascade.generate(
                LLMRequest(
                    messages=[
                        LLMMessage(role="system", content=sys_prompt),
                        LLMMessage(role="user", content=user_prompt),
                    ],
                    task_kind=TaskRouteKind.NL2CYPHER_1HOP,
                    response_schema=NL2CypherOutput,
                )
            )
            if not isinstance(resp.parsed_output, NL2CypherOutput):
                last_error = "Model did not return NL2CypherOutput."
                feedback = last_error
                continue

            cypher = resp.parsed_output.cypher
            params = resp.parsed_output.parameters
            ast_check = self._validator.validate(cypher)
            if not ast_check.is_valid:
                last_error = f"AST validation blocked Cypher: {'; '.join(ast_check.violations)}"
                feedback = last_error
                continue

            try:
                rows = self._runner(ast_check.normalized_query, params)
                return NL2CypherExecutionResult(
                    success=True,
                    cypher=ast_check.normalized_query,
                    parameters=params,
                    rows=rows,
                    attempts=attempt,
                )
            except Exception as exc:
                last_error = f"Execution error: {exc}"
                feedback = last_error

        return NL2CypherExecutionResult(
            success=False,
            attempts=self._max_retries + 1,
            error=last_error or "NL2Cypher execution failed.",
        )
