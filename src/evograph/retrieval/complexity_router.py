"""Strategy-swappable Complexity Routers directing Hot Path queries to Qwen3-4B or Qwen3-30B-A3B."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from evograph.graph.ontology import Domain
from evograph.serving.client import CascadeRouterClient, LLMMessage, LLMRequest
from evograph.serving.schemas import (
    QueryComplexityRoute,
    TaskRouteKind,
    build_prefix_cached_system_prompt,
)

_DOMAIN_CUES: dict[Domain, frozenset[str]] = {
    Domain.MECHANISTIC_INTERPRETABILITY: frozenset(
        {
            "mechanistic",
            "interpretability",
            "circuit",
            "circuits",
            "patching",
            "autoencoder",
            "autoencoders",
            "sae",
            "superposition",
            "induction",
            "ioi",
            "acdc",
            "self-repair",
            "hydra",
            "monosemanticity",
            "olah",
        }
    ),
    Domain.GRAPH_ML: frozenset(
        {
            "graphml",
            "gnn",
            "gnns",
            "gcn",
            "gat",
            "graphsage",
            "gin",
            "explainer",
            "pgexplainer",
            "subgraphx",
            "cal",
            "dir",
            "motif",
            "motifs",
            "temporal",
            "subgraph",
        }
    ),
    Domain.CAUSAL_AI: frozenset(
        {
            "causal",
            "causality",
            "abstraction",
            "do-calculus",
            "backdoor",
            "scm",
            "irm",
            "das",
            "iit",
            "scrubbing",
            "counterfactual",
            "dag-gnn",
            "pearl",
            "interchange",
            "intervention",
        }
    ),
}

_MULTIHOP_CUES: frozenset[str] = frozenset(
    {
        "trace",
        "lineage",
        "evolution",
        "bridge",
        "bridges",
        "connect",
        "connects",
        "relate",
        "relates",
        "refute",
        "refutes",
        "challenge",
        "challenges",
        "compare",
        "through",
        "via",
        "from",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-]*")


class ComplexityRouterStrategy(ABC):
    """Strategy interface classifying query hop depth and fast-path vs cascade routing."""

    @abstractmethod
    async def route(self, query: str) -> QueryComplexityRoute: ...


class HeuristicComplexityRouter(ComplexityRouterStrategy):
    """Zero-latency deterministic complexity router analyzing domain spans and lineage cues."""

    async def route(self, query: str) -> QueryComplexityRoute:
        tokens = set(_TOKEN_RE.findall(query.lower()))
        matched_domains = [domain for domain, cues in _DOMAIN_CUES.items() if bool(tokens & cues)]
        multihop_hits = len(tokens & _MULTIHOP_CUES)

        if len(matched_domains) >= 2:
            return QueryComplexityRoute(
                complexity="cross_domain_bridge",
                estimated_hops=min(4, max(2, len(matched_domains) + (1 if multihop_hits else 0))),
                target_domains=matched_domains,
                use_large_model=True,
                confidence=0.92,
            )

        if multihop_hits >= 2 or "lineage" in tokens or "trace" in tokens:
            return QueryComplexityRoute(
                complexity="multi_hop",
                estimated_hops=3 if ("trace" in tokens or "lineage" in tokens) else 2,
                target_domains=matched_domains or [Domain.CROSS_DOMAIN],
                use_large_model=True,
                confidence=0.86,
            )

        return QueryComplexityRoute(
            complexity="simple_1hop",
            estimated_hops=1,
            target_domains=matched_domains or [Domain.CROSS_DOMAIN],
            use_large_model=False,
            confidence=0.88,
        )


class LLMComplexityRouter(ComplexityRouterStrategy):
    """Qwen3-4B + xgrammar complexity router with automatic heuristic fallback."""

    def __init__(self, cascade_client: CascadeRouterClient) -> None:
        self._cascade = cascade_client
        self._fallback = HeuristicComplexityRouter()

    async def route(self, query: str) -> QueryComplexityRoute:
        sys_prompt = build_prefix_cached_system_prompt(
            "Classify the research query's hop complexity (simple_1hop, multi_hop, "
            "or cross_domain_bridge), target domains, and whether to escalate to Qwen3-30B-A3B."
        )
        try:
            resp = await self._cascade.generate(
                LLMRequest(
                    messages=[
                        LLMMessage(role="system", content=sys_prompt),
                        LLMMessage(role="user", content=query),
                    ],
                    task_kind=TaskRouteKind.ROUTING,
                    response_schema=QueryComplexityRoute,
                )
            )
            if isinstance(resp.parsed_output, QueryComplexityRoute):
                return resp.parsed_output
        except Exception:
            pass
        return await self._fallback.route(query)
