"""Hot Path orchestrator with fluent scholarly natural-language synthesis & dual-level chunks."""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import AsyncIterator, Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from evograph.graph.ontology import Domain, GraphNode, RelationType
from evograph.graph.uow import AbstractUnitOfWork
from evograph.guardrails.cypher_ast import CypherASTValidator, CypherValidationResult
from evograph.guardrails.grounding import GroundingVerificationResult, OutputGroundingVerifier
from evograph.guardrails.input_rails import InputGuardrail, InputGuardrailResult
from evograph.ingestion.embeddings import CharNgramHashEmbedder, EmbeddingProvider
from evograph.retrieval.complexity_router import (
    ComplexityRouterStrategy,
    HeuristicComplexityRouter,
)
from evograph.retrieval.retrievers import (
    RetrievalResult,
    VectorOnlyRetriever,
    build_retriever,
    serialize_subgraph,
)
from evograph.retrieval.semantic_cache import InMemorySemanticCache, SemanticCache
from evograph.serving.client import CascadeRouterClient, LLMMessage, LLMRequest
from evograph.serving.schemas import (
    CitationRef,
    GroundedAnswerOutput,
    QueryComplexityRoute,
    TaskRouteKind,
    build_prefix_cached_system_prompt,
)
from evograph.telemetry import log_langfuse_trace

_RELATION_NATURAL_VERBS: dict[RelationType, str] = {
    RelationType.EXTENDS_METHOD: "builds directly upon",
    RelationType.REFUTES_CLAIM: "challenges and refutes key claims in",
    RelationType.ADAPTS_THEORY_FROM: "adapts formal theoretical foundations from",
    RelationType.BRIDGES_TO: "forms an interdisciplinary bridge connecting to",
    RelationType.USES_METHOD: "employs",
    RelationType.EVALUATES_ON: "evaluates its effectiveness on",
    RelationType.INTRODUCES: "introduces",
    RelationType.CITES: "references",
}

_DOMAIN_LABELS: dict[Domain, str] = {
    Domain.MECHANISTIC_INTERPRETABILITY: "Mechanistic Interpretability",
    Domain.GRAPH_ML: "GraphML",
    Domain.CAUSAL_AI: "Causal AI",
    Domain.CROSS_DOMAIN: "Cross-Domain Research",
}


_COREFERENCE_RE = re.compile(
    r"\b(it|its|that|this|they|them|their|those|these|such|previous|above|"
    r"same|former|latter|compare(?:d)?\s+to\s+that|what\s+about)\b",
    re.IGNORECASE,
)


class ConversationTurn(BaseModel):
    """Single prior user/assistant turn used for multi-turn coreference rewriting."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)
    entity_names: list[str] = Field(default_factory=list)


def rewrite_followup_query(
    query: str,
    history: list[ConversationTurn],
) -> tuple[str, bool]:
    """Expand anaphoric follow-up questions using prior turn entity names or topics."""
    if not history:
        return query, False

    word_count = len(query.split())
    needs_context = bool(_COREFERENCE_RE.search(query)) or word_count <= 5
    if not needs_context:
        return query, False

    recent_entities: list[str] = []
    for turn in reversed(history[-4:]):
        for name in turn.entity_names:
            if name and name not in recent_entities:
                recent_entities.append(name)
            if len(recent_entities) >= 4:
                break
        if len(recent_entities) >= 4:
            break

    if recent_entities:
        anchor = ", ".join(recent_entities)
        return f"{query} (regarding {anchor})", True

    last_user = next((t.content for t in reversed(history) if t.role == "user"), "")
    if last_user:
        snippet = last_user.strip().rstrip("?.!")[:110]
        return f"{query} (following up on: {snippet})", True
    return query, False


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    strategy: str = "bridge_aware"
    k_hop: int = Field(default=2, ge=1, le=4)
    top_k: int = Field(default=4, ge=1, le=12)
    year_min: int | None = Field(default=None, ge=1900, le=2100)
    year_max: int | None = Field(default=None, ge=1900, le=2100)
    relation_types: list[RelationType] | None = None
    history: list[ConversationTurn] = Field(default_factory=list)
    compare_vector_rag: bool = False
    bypass_cache: bool = False


class VectorBaselineComparison(BaseModel):
    answer: str
    citations: list[CitationRef] = Field(default_factory=list)
    retrieved_node_ids: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    grounding: GroundingVerificationResult


class QueryResponse(BaseModel):
    query: str
    effective_query: str = ""
    rewritten_from_history: bool = False
    blocked: bool = False
    input_guardrail: InputGuardrailResult
    cache_hit: bool = False
    route: QueryComplexityRoute | None = None
    cypher_validation: CypherValidationResult | None = None
    retrieval: RetrievalResult | None = None
    answer: str = ""
    citations: list[CitationRef] = Field(default_factory=list)
    grounding: GroundingVerificationResult | None = None
    model_used: str = "natural-language-graph-synthesizer"
    total_latency_ms: float = 0.0
    vector_baseline: VectorBaselineComparison | None = None


def _fmt_node(node: GraphNode) -> str:
    yr = f" ({node.year})" if node.year else ""
    return f"**{node.name}**{yr}"


def _synthesize_natural_language_answer(
    query: str,
    retrieval: RetrievalResult,
    *,
    min_relevance_for_answer: float = 0.18,
) -> GroundedAnswerOutput:
    """Synthesize fluent, citation-numbered scholarly Markdown prose from graph + PDF chunks."""
    if not retrieval.nodes or retrieval.max_relevance_score < min_relevance_for_answer:
        return GroundedAnswerOutput(
            answer=(
                "I do not have sufficient grounded evidence in the EvoGraph research graph "
                "to answer this question reliably. Try asking about Mechanistic Interpretability, "
                "GraphML, or Causal AI concepts indexed in the corpus."
            ),
            citations=[],
            confidence=1.0,
            abstained=True,
        )

    node_by_id = {n.id: n for n in retrieval.nodes}
    citations: list[CitationRef] = []
    cite_index: dict[tuple[str, str | None], int] = {}

    def _cite(entity_id: str, edge_id: str | None = None, source_paper: str = "") -> str:
        key = (entity_id, edge_id)
        if key not in cite_index:
            citations.append(
                CitationRef(entity_id=entity_id, edge_id=edge_id, source_paper=source_paper)
            )
            cite_index[key] = len(citations)
        return f"[{cite_index[key]}]"

    sections: list[str] = []

    # 1. Direct Natural-Language Overview anchored on top seed entities
    seed_nodes = [node_by_id[sid] for sid in retrieval.seed_node_ids if sid in node_by_id][:3]
    if not seed_nodes:
        seed_nodes = retrieval.nodes[:3]

    overview_parts: list[str] = []
    for node in seed_nodes:
        dom_label = _DOMAIN_LABELS.get(node.domain, node.domain.value)
        paper = node.source_papers[0] if node.source_papers else ""
        c_tag = _cite(node.id, None, paper)
        artic_note = (
            " (a foundational articulation concept in the graph)" if node.is_articulation else ""
        )
        desc = node.description.rstrip(".") if node.description else "a core research concept"
        lower_desc = desc[0].lower() + desc[1:] if len(desc) > 1 else desc
        overview_parts.append(
            f"{_fmt_node(node)} in *{dom_label}*{artic_note} represents {lower_desc} {c_tag}."
        )
    sections.append("### Direct Synthesis\n" + " ".join(overview_parts))

    # 2. Evolutionary Lineage & Cross-Domain Bridges written in fluent English (no raw ALL_CAPS!)
    if retrieval.edges:
        bridge_edges = [e for e in retrieval.edges if e.is_cross_domain or e.is_bridge]
        ordered_edges = bridge_edges + [e for e in retrieval.edges if e not in bridge_edges]
        lineage_bullets: list[str] = []
        for edge in ordered_edges[:6]:
            src = node_by_id.get(edge.source_id)
            tgt = node_by_id.get(edge.target_id)
            if src is None or tgt is None:
                continue
            verb = _RELATION_NATURAL_VERBS.get(edge.relation_type, "relates to")
            c_tag = _cite(edge.source_id, edge.id, edge.source_paper)
            ev = edge.evidence.strip().rstrip(".")
            cross_prefix = (
                f"**Cross-Domain Transfer ({_DOMAIN_LABELS.get(src.domain, '')} → "
                f"{_DOMAIN_LABELS.get(tgt.domain, '')}):** "
                if edge.is_cross_domain
                else ""
            )
            sentence = f"- {cross_prefix}{_fmt_node(src)} {verb} {_fmt_node(tgt)} {c_tag}" + (
                f" — {ev}." if ev else "."
            )
            lineage_bullets.append(sentence)

        if lineage_bullets:
            sections.append(
                "### Evolutionary Lineage & Interdisciplinary Bridges\n"
                + "\n".join(lineage_bullets)
            )

    # 3. Quantitative & Empirical Comparison Table when QuantitativeClaims match the subgraph
    if retrieval.claims:
        table_rows = [
            "| Method / Concept | Benchmark / Dataset | Metric | Empirical Finding |",
            "|---|---|---|---|",
        ]
        for claim in retrieval.claims[:4]:
            ent = node_by_id.get(claim.entity_id)
            ent_label = ent.name if ent else claim.entity_id
            c_tag = _cite(claim.entity_id, None, claim.paper_id)
            safe_stmt = claim.statement.replace("|", "/")
            table_rows.append(
                f"| **{ent_label}** {c_tag} | {claim.dataset or 'Benchmark'} | "
                f"{claim.metric or 'Result'} (`{claim.value}`) | {safe_stmt} |"
            )
        sections.append("### Empirical & Quantitative Comparison\n" + "\n".join(table_rows))

    # 4. Supporting Excerpts from Real Indexed arXiv PDF Chunks (Dual-Level GraphRAG!)
    if retrieval.chunks:
        chunk_bullets: list[str] = []
        for chunk in retrieval.chunks[:3]:
            linked_entity = (
                chunk.entity_ids[0]
                if chunk.entity_ids and chunk.entity_ids[0] in node_by_id
                else seed_nodes[0].id
            )
            c_tag = _cite(linked_entity, None, chunk.paper_id)
            snippet = chunk.text[:320].rstrip()
            if len(chunk.text) > 320:
                snippet = snippet.rsplit(" ", 1)[0] + "..."
            paper_label = chunk.paper_title or chunk.paper_id
            chunk_bullets.append(
                f"- **{paper_label}** (*{chunk.section_heading}, p.{chunk.page_number}*) "
                f'{c_tag}: "{snippet}"'
            )
        sections.append("### Supporting Evidence from Indexed Papers\n" + "\n".join(chunk_bullets))

    # 4. Community Summaries for global thematic questions
    if retrieval.community_summaries:
        sections.append(
            "### Broader Research Landscape\n"
            + "\n".join(f"- {s}" for s in retrieval.community_summaries[:3])
        )

    return GroundedAnswerOutput(
        answer="\n\n".join(sections),
        citations=citations,
        confidence=0.92,
        abstained=False,
    )


class HotPathQueryService:
    """Executes the low-latency Hot Path query pipeline with natural-language synthesis."""

    def __init__(
        self,
        *,
        uow_factory: Callable[[], AbstractUnitOfWork],
        embedder: EmbeddingProvider | None = None,
        cache: SemanticCache | None = None,
        complexity_router: ComplexityRouterStrategy | None = None,
        input_guardrail: InputGuardrail | None = None,
        cypher_validator: CypherASTValidator | None = None,
        grounding_verifier: OutputGroundingVerifier | None = None,
        cascade_client: CascadeRouterClient | None = None,
        abstention_threshold: float = 0.18,
    ) -> None:
        self._uow_factory = uow_factory
        self.embedder = embedder or CharNgramHashEmbedder()
        self.cache = cache or InMemorySemanticCache()
        self.complexity_router = complexity_router or HeuristicComplexityRouter()
        self.input_guardrail = input_guardrail or InputGuardrail()
        self.cypher_validator = cypher_validator or CypherASTValidator()
        self.grounding_verifier = grounding_verifier or OutputGroundingVerifier()
        self._cascade = cascade_client
        self.abstention_threshold = abstention_threshold

        self.total_queries = 0
        self.blocked_queries = 0
        self.latencies_ms: list[float] = []

    def _build_synthesis_messages(
        self,
        query: str,
        retrieval: RetrievalResult,
    ) -> list[LLMMessage]:
        sys_prompt = build_prefix_cached_system_prompt(
            "Write a clear, thorough, fluent scholarly answer in Markdown grounded strictly in "
            "the retrieved graph entities, directional lineages, and arXiv paper excerpts.\n"
            "Style rules:\n"
            "- Use natural academic prose and human concept names (e.g., 'Activation Patching', "
            "'Causal Abstraction') — NEVER write raw snake_case IDs or ALL_CAPS relation labels "
            "like EXTENDS_METHOD or BRIDGES_TO in your prose.\n"
            "- Explain *how* and *why* ideas evolved or refuted prior claims, using details "
            "from the supporting paper excerpts.\n"
            "- Use numbered inline citations [1], [2] and map every citation to exact entity_id "
            "and edge_id values in the structured citations list.\n"
            "- If the retrieved context cannot answer the question, set abstained=true."
        )
        return [
            LLMMessage(role="system", content=sys_prompt),
            LLMMessage(
                role="user",
                content=f"Retrieved Context:\n{retrieval.serialized_context}\n\nQuestion: {query}",
            ),
        ]

    async def _generate_answer(
        self,
        query: str,
        route: QueryComplexityRoute,
        retrieval: RetrievalResult,
    ) -> tuple[GroundedAnswerOutput, str]:
        # Enforce evidence-sufficiency abstention BEFORE calling any live LLM.
        if not retrieval.nodes or retrieval.max_relevance_score < self.abstention_threshold:
            return (
                _synthesize_natural_language_answer(
                    query, retrieval, min_relevance_for_answer=self.abstention_threshold
                ),
                (
                    self._cascade.small_client.endpoint.name
                    if self._cascade is not None
                    else "natural-language-graph-synthesizer"
                ),
            )

        if self._cascade is None:
            return (
                _synthesize_natural_language_answer(
                    query, retrieval, min_relevance_for_answer=self.abstention_threshold
                ),
                "natural-language-graph-synthesizer",
            )

        messages = self._build_synthesis_messages(query, retrieval)
        task_kind = (
            TaskRouteKind.CROSS_DOMAIN_SYNTHESIS
            if route.use_large_model
            else TaskRouteKind.NL2CYPHER_1HOP
        )
        use_schema = getattr(self._cascade.small_client, "_enable_guided_decoding", True)
        try:
            resp = await self._cascade.generate(
                LLMRequest(
                    messages=messages,
                    task_kind=task_kind,
                    response_schema=GroundedAnswerOutput if use_schema else None,
                    max_tokens=512,
                )
            )
            if isinstance(resp.parsed_output, GroundedAnswerOutput):
                return resp.parsed_output, resp.model_used
            # Live Ollama / non-xgrammar text mode: accept fluent grounded Markdown prose,
            # strip any residual ALL_CAPS relation enum labels, and attach subgraph citations.
            raw_text = (resp.content or "").strip()
            if raw_text:
                for rel_enum, natural_verb in _RELATION_NATURAL_VERBS.items():
                    raw_text = re.sub(rf"\b{rel_enum.value}\b", natural_verb, raw_text)
                cites = [
                    CitationRef(
                        entity_id=n.id,
                        source_paper=n.source_papers[0] if n.source_papers else "",
                    )
                    for n in retrieval.nodes[:6]
                ]
                for edge in retrieval.edges[:4]:
                    cites.append(
                        CitationRef(
                            entity_id=edge.source_id,
                            edge_id=edge.id,
                            source_paper=edge.source_paper,
                        )
                    )
                return (
                    GroundedAnswerOutput(
                        answer=raw_text,
                        citations=cites,
                        abstained=False,
                        confidence=0.9,
                    ),
                    resp.model_used,
                )
        except Exception:
            pass

        return (
            _synthesize_natural_language_answer(query, retrieval),
            "natural-language-graph-synthesizer:fallback",
        )

    async def execute(self, request: QueryRequest) -> QueryResponse:
        start = time.perf_counter()
        self.total_queries += 1

        # 1. Input Guardrails
        rail = self.input_guardrail.check(request.query)
        if not rail.allowed:
            self.blocked_queries += 1
            elapsed = (time.perf_counter() - start) * 1000.0
            self.latencies_ms.append(elapsed)
            return QueryResponse(
                query=request.query,
                blocked=True,
                input_guardrail=rail,
                answer=rail.blocked_reason or "Request blocked by input guardrails.",
                total_latency_ms=round(elapsed, 3),
            )

        clean_query = rail.sanitized_query
        effective_query, rewritten = rewrite_followup_query(clean_query, request.history)
        query_vec = await asyncio.to_thread(self.embedder.embed, effective_query)

        # 2. Filter-scoped & directional-safe Semantic Cache lookup
        rel_scope = ",".join(sorted(r.value for r in (request.relation_types or [])))
        cache_scope = (
            f"s={request.strategy}|k={request.k_hop}|top={request.top_k}|"
            f"ymin={request.year_min}|ymax={request.year_max}|rels={rel_scope}"
        )
        cacheable = (
            not request.bypass_cache
            and not request.compare_vector_rag
            and not rewritten
        )
        if cacheable:
            cached = await self.cache.get(
                query_vec, scope_key=cache_scope, query_text=clean_query
            )
            if cached is not None:
                resp = QueryResponse.model_validate(cached)
                resp.cache_hit = True
                resp.total_latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
                self.latencies_ms.append(resp.total_latency_ms)
                return resp

        # 3. Complexity Routing
        route = await self.complexity_router.route(effective_query)

        # 4. Dual-Level GraphRAG Retrieval (offloaded to threadpool to avoid blocking event loop)
        retriever = build_retriever(request.strategy, k_hop=request.k_hop)

        def _run_retrieval() -> tuple[RetrievalResult, RetrievalResult | None]:
            with self._uow_factory() as uow:
                ret = retriever.retrieve(
                    effective_query,
                    uow.repo,
                    self.embedder,
                    top_k=request.top_k,
                    year_min=request.year_min,
                    year_max=request.year_max,
                    relation_types=request.relation_types,
                )
                vec_ret = (
                    VectorOnlyRetriever().retrieve(
                        effective_query,
                        uow.repo,
                        self.embedder,
                        top_k=request.top_k,
                        year_min=request.year_min,
                        year_max=request.year_max,
                    )
                    if request.compare_vector_rag
                    else None
                )
                return ret, vec_ret

        retrieval, vector_retrieval = await asyncio.to_thread(_run_retrieval)

        # 4b. Indirect Prompt-Injection Defense on Retrieved PDF Chunks
        if retrieval.chunks:
            safe_chunks, quarantined_ids = self.input_guardrail.filter_retrieved_chunks(
                retrieval.chunks
            )
            if quarantined_ids:
                retrieval.chunks = safe_chunks
                retrieval.serialized_context = serialize_subgraph(
                    retrieval.nodes,
                    retrieval.edges,
                    chunks=retrieval.chunks,
                    community_summaries=retrieval.community_summaries,
                )

        # 5. Deterministic Read-Only Cypher AST Validation
        cypher_check = self.cypher_validator.validate(retrieval.cypher_used)
        if not cypher_check.is_valid:
            self.blocked_queries += 1
            elapsed = (time.perf_counter() - start) * 1000.0
            return QueryResponse(
                query=clean_query,
                blocked=True,
                input_guardrail=rail,
                route=route,
                cypher_validation=cypher_check,
                answer=f"Blocked unsafe Cypher query: {'; '.join(cypher_check.violations)}",
                total_latency_ms=round(elapsed, 3),
            )

        # 6. Natural-Language Answer Synthesis + Sentence-Level Output Grounding Verification
        grounded_out, model_used = await self._generate_answer(effective_query, route, retrieval)
        grounding = self.grounding_verifier.verify(
            grounded_out,
            retrieval.nodes,
            retrieval.edges,
            retrieved_chunks=retrieval.chunks,
            retrieved_claims=retrieval.claims,
        )

        vector_comparison: VectorBaselineComparison | None = None
        if vector_retrieval is not None:
            vec_out = _synthesize_natural_language_answer(clean_query, vector_retrieval)
            vec_ground = self.grounding_verifier.verify(
                vec_out, vector_retrieval.nodes, vector_retrieval.edges
            )
            vector_comparison = VectorBaselineComparison(
                answer=vec_out.answer,
                citations=vec_out.citations,
                retrieved_node_ids=[n.id for n in vector_retrieval.nodes],
                latency_ms=vector_retrieval.latency_ms,
                grounding=vec_ground,
            )

        elapsed = round((time.perf_counter() - start) * 1000.0, 3)
        self.latencies_ms.append(elapsed)

        response = QueryResponse(
            query=clean_query,
            effective_query=effective_query,
            rewritten_from_history=rewritten,
            blocked=False,
            input_guardrail=rail,
            cache_hit=False,
            route=route,
            cypher_validation=cypher_check,
            retrieval=retrieval,
            answer=grounded_out.answer,
            citations=grounded_out.citations,
            grounding=grounding,
            model_used=model_used,
            total_latency_ms=elapsed,
            vector_baseline=vector_comparison,
        )

        if cacheable and grounding.is_grounded and not grounded_out.abstained:
            await self.cache.set(
                clean_query,
                query_vec,
                response.model_dump(mode="json"),
                scope_key=cache_scope,
            )

        log_langfuse_trace(
            name="hot_path_query",
            input_data={"query": clean_query, "strategy": request.strategy},
            output_data={
                "model_used": model_used,
                "grounding_score": grounding.grounding_score,
                "latency_ms": elapsed,
            },
        )
        return response

    @property
    def synthesizer_mode(self) -> str:
        if self._cascade is None:
            return "natural-language-graph-synthesizer"
        return f"live-llm ({self._cascade.small_client.endpoint.name})"

    async def stream_execute(self, request: QueryRequest) -> AsyncIterator[dict[str, Any]]:
        """Stream live SSE tokens from Ollama/vLLM when active, else structured prose chunks."""
        # If a live LLM cascade is configured, attempt direct SSE token streaming after retrieval
        if self._cascade is not None and not request.compare_vector_rag:
            rail = self.input_guardrail.check(request.query)
            if not rail.allowed:
                res = await self.execute(request)
                yield {"type": "token", "delta": res.answer}
                yield {"type": "complete", "response": res.model_dump(mode="json")}
                return

            start = time.perf_counter()
            clean_query = rail.sanitized_query
            route = await self.complexity_router.route(clean_query)
            with self._uow_factory() as uow:
                retriever = build_retriever(request.strategy, k_hop=request.k_hop)
                retrieval = retriever.retrieve(
                    clean_query,
                    uow.repo,
                    self.embedder,
                    top_k=request.top_k,
                    year_min=request.year_min,
                    year_max=request.year_max,
                    relation_types=request.relation_types,
                )
            cypher_check = self.cypher_validator.validate(retrieval.cypher_used)
            if cypher_check.is_valid and retrieval.nodes and retrieval.max_relevance_score >= 0.18:
                stream_messages = self._build_synthesis_messages(clean_query, retrieval)
                task_kind = (
                    TaskRouteKind.CROSS_DOMAIN_SYNTHESIS
                    if route.use_large_model
                    else TaskRouteKind.NL2CYPHER_1HOP
                )
                llm_req = LLMRequest(
                    messages=stream_messages,
                    task_kind=task_kind,
                    response_schema=None,
                )
                collected: list[str] = []
                try:
                    async for delta in self._cascade.stream_tokens(llm_req):
                        collected.append(delta)
                        yield {"type": "token", "delta": delta}
                    full_answer = "".join(collected).strip()
                    if full_answer:
                        cites = [
                            CitationRef(
                                entity_id=n.id,
                                source_paper=n.source_papers[0] if n.source_papers else "",
                            )
                            for n in retrieval.nodes[:4]
                        ]
                        grounded_out = GroundedAnswerOutput(
                            answer=full_answer,
                            citations=cites,
                            confidence=0.9,
                        )
                        grounding = self.grounding_verifier.verify(
                            grounded_out,
                            retrieval.nodes,
                            retrieval.edges,
                            retrieved_chunks=retrieval.chunks,
                            retrieved_claims=retrieval.claims,
                        )
                        elapsed = round((time.perf_counter() - start) * 1000.0, 3)
                        self.total_queries += 1
                        self.latencies_ms.append(elapsed)
                        resp = QueryResponse(
                            query=clean_query,
                            blocked=False,
                            input_guardrail=rail,
                            cache_hit=False,
                            route=route,
                            cypher_validation=cypher_check,
                            retrieval=retrieval,
                            answer=full_answer,
                            citations=cites,
                            grounding=grounding,
                            model_used=self._cascade.small_client.endpoint.name,
                            total_latency_ms=elapsed,
                        )
                        yield {"type": "complete", "response": resp.model_dump(mode="json")}
                        return
                except Exception:
                    # Graceful fallback to full execute() pipeline below
                    pass

        result = await self.execute(request)
        if result.blocked or not result.answer:
            yield {"type": "token", "delta": result.answer}
            yield {"type": "complete", "response": result.model_dump(mode="json")}
            return

        pieces = result.answer.splitlines(keepends=True)
        for line in pieces:
            words = line.split(" ")
            for idx, word in enumerate(words):
                token = word if idx == 0 else f" {word}"
                yield {"type": "token", "delta": token}
        yield {"type": "complete", "response": result.model_dump(mode="json")}

    def telemetry_summary(self) -> dict[str, Any]:
        avg_lat = sum(self.latencies_ms) / len(self.latencies_ms) if self.latencies_ms else 0.0
        return {
            "total_queries": self.total_queries,
            "blocked_queries": self.blocked_queries,
            "avg_latency_ms": round(avg_lat, 3),
            "semantic_cache": self.cache.stats(),
        }
