"""Async FastAPI Gateway: Hot Path Q&A, WebSockets, Graph Explorer, PDF Upload, HITL, & Metrics."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import uuid
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Annotated, Any

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Gauge, generate_latest
from pydantic import BaseModel, Field

from evograph import __version__
from evograph.api.security import (
    MAX_PDF_UPLOAD_BYTES,
    SlidingWindowRateLimiter,
    attach_rate_limit_headers,
    verify_write_api_key,
)
from evograph.api.service import HotPathQueryService, QueryRequest, QueryResponse
from evograph.config import EvoGraphConfig, load_config
from evograph.graph.commands import (
    ApplyStructuralTagsCommand,
    CommandManager,
    GraphCommand,
    UpsertEdgeCommand,
    UpsertNodeCommand,
)
from evograph.graph.ontology import (
    Domain,
    EntityType,
    EvolutionaryEdge,
    GraphNode,
    PaperChunk,
    QuantitativeClaim,
    RelationType,
)
from evograph.graph.repository import InMemoryGraphStore
from evograph.graph.schema import Neo4jSchemaManager
from evograph.graph.tarjan import TarjanStructuralEngine
from evograph.graph.uow import AbstractUnitOfWork, InMemoryUnitOfWork, Neo4jUnitOfWork
from evograph.ingestion.agent import IngestionAgent
from evograph.ingestion.checkpoints import (
    CheckpointStore,
    InMemoryCheckpointStore,
    PostgresCheckpointStore,
)
from evograph.ingestion.embeddings import (
    CharNgramHashEmbedder,
    DenseTransformerEmbedder,
    EmbeddingProvider,
    OllamaEmbedder,
)
from evograph.ingestion.parser import StructuredTextParser
from evograph.ingestion.pdf_cleaner import (
    clean_pdf_page_text,
    detect_section_heading,
    extract_quantitative_claims_from_text,
)
from evograph.ingestion.queue import (
    IngestionJob,
    IngestionStreamQueue,
    InMemoryStreamQueue,
    RedisStreamQueue,
)
from evograph.ingestion.seed_corpus import (
    EXPANDED_BENCHMARK_QUESTIONS,
    GOLDEN_QUANTITATIVE_CLAIMS,
    seed_golden_corpus,
)
from evograph.ingestion.stages import HITLDecision, IngestionState
from evograph.ingestion.track5_eval import run_track5_entity_resolution_sweep
from evograph.retrieval.communities import (
    detect_research_communities,
    find_shortest_lineage_path,
    simulate_articulation_removal,
)
from evograph.retrieval.semantic_cache import RedisSemanticCache
from evograph.retrieval.track1_eval import run_track1_retrieval_sweep
from evograph.serving.client import CascadeRouterClient
from evograph.serving.local_llm import auto_detect_cascade_client
from evograph.serving.vllm_launch import build_track4_sweep_configs
from evograph.telemetry import configure_logging, init_telemetry
from evograph.training.tracks_2_3_eval import (
    build_track2_experiment_matrix,
    evaluate_track3_moe_routing_comparison,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_CHUNKS_INDEX = _REPO_ROOT / "data" / "experiments" / "pdf_chunks_index.json"
_DEFAULT_CLAIMS_INDEX = _REPO_ROOT / "data" / "experiments" / "pdf_claims_index.json"


class IngestSubmitRequest(BaseModel):
    paper_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    domain_hint: Domain | None = None
    year: int | None = Field(default=None, ge=1900, le=2100)
    raw_text: str = Field(..., min_length=1)


class HITLReviewRequest(BaseModel):
    decisions: list[HITLDecision]


def _load_indexed_pdf_chunks(
    uow_factory: Callable[[], AbstractUnitOfWork],
    chunks_path: Path = _DEFAULT_CHUNKS_INDEX,
    claims_path: Path = _DEFAULT_CLAIMS_INDEX,
) -> int:
    """Hydrate indexed arXiv PDF chunks and claims into the repository when present on disk."""
    loaded = 0
    if chunks_path.exists():
        try:
            raw_items = json.loads(chunks_path.read_text(encoding="utf-8"))
            with uow_factory() as uow:
                for item in raw_items:
                    uow.repo.upsert_chunk(PaperChunk.model_validate(item))
                uow.commit()
            loaded = len(raw_items)
        except Exception:
            loaded = 0
    if claims_path.exists():
        try:
            raw_claims = json.loads(claims_path.read_text(encoding="utf-8"))
            with uow_factory() as uow:
                for item in raw_claims:
                    uow.repo.upsert_claim(QuantitativeClaim.model_validate(item))
                uow.commit()
        except Exception:
            pass
    return loaded


def _select_embedder(dim: int, *, prefer_neural: bool = False) -> EmbeddingProvider:
    """Prefer live Ollama neural embedder -> cached BGE neural embedder -> hash fallback."""
    if prefer_neural:
        ollama_url = os.getenv("EVOGRAPH_OLLAMA_EMBED_URL", "http://127.0.0.1:11434").rstrip("/")
        try:
            import httpx

            with httpx.Client(timeout=0.4, trust_env=False) as client:
                resp = client.get(f"{ollama_url}/api/tags")
                if resp.status_code == 200:
                    models = [
                        str(m.get("name", ""))
                        for m in resp.json().get("models", [])
                        if isinstance(m, dict)
                    ]
                    for pref in ("mxbai-embed-large", "bge-large", "nomic-embed-text"):
                        matched = next((m for m in models if pref in m.lower()), None)
                        if matched:
                            return OllamaEmbedder(model=matched, base_url=ollama_url, dim=dim)
        except Exception:
            pass

        neural = DenseTransformerEmbedder(fallback_dim=dim, local_files_only=True)
        if neural.is_neural_active:
            return neural
    return CharNgramHashEmbedder(dim=dim)


async def drain_ingestion_queue_once(container: AppContainer) -> dict[str, Any]:
    """Process any pending queued ingestion jobs via IngestionAgent or offline heuristic mode."""
    messages = await container.stream_queue.read_batch(
        consumer_name="api-bg-worker", count=10, block_ms=50
    )
    if not messages:
        return {"processed_jobs": 0, "committed_nodes": [], "extracted_claims": 0}

    committed_nodes: list[str] = []
    total_claims = 0
    tarjan = TarjanStructuralEngine()

    for msg in messages:
        job = msg.job
        if container.ingestion_agent is not None:
            state = await container.ingestion_agent.ingest(job)
            committed_nodes.extend(state.committed_node_ids)
            await container.stream_queue.ack(msg.message_id)
            continue

        # Offline heuristic ingestion: clean text, link to matching concepts, extract chunks/claims
        cleaned = clean_pdf_page_text(job.raw_text or "")
        section = detect_section_heading(cleaned, default="Abstract")
        node_id = job.paper_id.lower().replace("-", "_").replace(" ", "_")
        domain = job.domain_hint or Domain.CROSS_DOMAIN
        desc = " ".join(cleaned.split())[:260] or job.title

        new_node = GraphNode(
            id=node_id,
            name=job.title,
            entity_type=EntityType.PAPER,
            domain=domain,
            description=desc,
            year=job.year,
            source_papers=[job.paper_id],
            embedding=container.embedder.embed(f"{job.title} {desc}"),
        )

        with container.uow_factory() as uow:
            existing_nodes = uow.repo.list_nodes()

        # Find up to 2 existing concepts mentioned in the uploaded paper text to link lineages
        lower_text = cleaned.lower()
        linked_targets = [
            n.id
            for n in existing_nodes
            if n.id != node_id
            and (n.name.lower() in lower_text or n.id.replace("_", " ") in lower_text)
        ][:2]

        cmds: list[GraphCommand] = [UpsertNodeCommand(new_node)]
        for tgt_id in linked_targets:
            cmds.append(
                UpsertEdgeCommand(
                    EvolutionaryEdge(
                        source_id=node_id,
                        target_id=tgt_id,
                        relation_type=RelationType.EXTENDS_METHOD,
                        confidence=0.82,
                        evidence=f"Uploaded paper '{job.title}' references and builds on {tgt_id}.",
                        source_paper=job.paper_id,
                    )
                )
            )
        container.command_manager.execute_batch(cmds)

        extracted_claims = extract_quantitative_claims_from_text(
            cleaned, paper_id=job.paper_id, entity_id=node_id, max_claims=3
        )
        chunk = PaperChunk(
            chunk_id=f"{job.paper_id}::upload::c0",
            paper_id=job.paper_id,
            paper_title=job.title,
            section_heading=section,
            page_number=1,
            text=" ".join(cleaned.split())[:680] or job.title,
            entity_ids=[node_id, *linked_targets],
            embedding=container.embedder.embed(f"{job.title} {desc}"),
        )
        with container.uow_factory() as uow:
            uow.repo.upsert_chunk(chunk)
            for claim in extracted_claims:
                uow.repo.upsert_claim(claim)
            uow.commit()
            all_nodes = uow.repo.list_nodes()
            all_edges = uow.repo.list_edges()

        analysis = tarjan.analyze(all_nodes, all_edges)
        container.command_manager.execute_batch([ApplyStructuralTagsCommand(analysis)])
        committed_nodes.append(node_id)
        total_claims += len(extracted_claims)
        await container.stream_queue.ack(msg.message_id)

    return {
        "processed_jobs": len(messages),
        "committed_nodes": committed_nodes,
        "extracted_claims": total_claims,
    }


class AppContainer:
    """Dependency injection container wiring Hot Path & Cold Path services cleanly."""

    def __init__(
        self,
        *,
        config: EvoGraphConfig,
        uow_factory: Callable[[], AbstractUnitOfWork],
        command_manager: CommandManager,
        query_service: HotPathQueryService,
        stream_queue: IngestionStreamQueue,
        checkpoint_store: CheckpointStore,
        embedder: EmbeddingProvider,
        ingestion_agent: IngestionAgent | None = None,
        store_mode: str = "in_memory_seeded",
    ) -> None:
        self.config = config
        self.uow_factory = uow_factory
        self.command_manager = command_manager
        self.query_service = query_service
        self.stream_queue = stream_queue
        self.checkpoint_store = checkpoint_store
        self.embedder = embedder
        self.ingestion_agent = ingestion_agent
        self.store_mode = store_mode

    def runtime_status(self) -> dict[str, Any]:
        """Return live runtime health, active backend tiers, and graph/chunk/claim counts."""
        with self.uow_factory() as uow:
            node_count = len(uow.repo.list_nodes())
            edge_count = len(uow.repo.list_edges())
            chunk_count = len(uow.repo.list_chunks())
            claim_count = len(uow.repo.list_claims())
        pending_hitl = len(self.checkpoint_store.list_by_status("awaiting_hitl"))
        embedder_name = type(self.embedder).__name__
        if isinstance(self.embedder, OllamaEmbedder):
            embedder_name = f"OllamaEmbedder ({self.embedder.model_name})"
        elif isinstance(self.embedder, DenseTransformerEmbedder) and self.embedder.is_neural_active:
            embedder_name = "DenseTransformerEmbedder (BGE)"
        return {
            "store_mode": self.store_mode,
            "synthesizer_mode": self.query_service.synthesizer_mode,
            "embedder_mode": embedder_name,
            "node_count": node_count,
            "edge_count": edge_count,
            "chunk_count": chunk_count,
            "claim_count": claim_count,
            "pending_hitl_count": pending_hitl,
            "version": __version__,
        }

    @classmethod
    def build_live(
        cls,
        config: EvoGraphConfig | None = None,
        cascade_client: CascadeRouterClient | None = None,
    ) -> AppContainer:
        """Build container wired to live Docker Neo4j, Redis, PostgreSQL, & auto-detected LLM."""
        import redis.asyncio as aioredis
        from neo4j import GraphDatabase

        cfg = config or load_config()
        driver = GraphDatabase.driver(
            cfg.neo4j.uri,
            auth=(cfg.neo4j.user, cfg.neo4j.password),
        )

        def uow_factory() -> AbstractUnitOfWork:
            return Neo4jUnitOfWork(driver, database=cfg.neo4j.database)

        embedder = _select_embedder(cfg.neo4j.embedding_dim, prefer_neural=True)
        cmd_mgr = CommandManager(uow_factory)

        # Ensure idempotent Neo4j constraints/vector indexes & seed Golden 30 + claims if missing.
        with driver.session(database=cfg.neo4j.database) as session:
            Neo4jSchemaManager(cfg.neo4j).apply(session)
        with uow_factory() as uow:
            existing_count = len(uow.repo.list_nodes())
            existing_claim_ids = {c.claim_id for c in uow.repo.list_claims()}
        if existing_count == 0:
            seed_golden_corpus(
                uow_factory=uow_factory,
                command_manager=cmd_mgr,
                embedder=embedder,
            )
            _load_indexed_pdf_chunks(uow_factory)
        else:
            missing_golden_claims = [
                claim
                for claim in GOLDEN_QUANTITATIVE_CLAIMS
                if claim.claim_id not in existing_claim_ids
            ]
            if missing_golden_claims:
                with uow_factory() as uow:
                    for claim in missing_golden_claims:
                        uow.repo.upsert_claim(claim)
                    uow.commit()
        redis_client = aioredis.from_url(cfg.redis.url)
        queue = RedisStreamQueue(
            redis_client,
            stream_key=cfg.redis.ingestion_stream_key,
            consumer_group=cfg.redis.ingestion_consumer_group,
        )
        cache = RedisSemanticCache(
            redis_client,
            similarity_threshold=cfg.redis.semantic_cache_threshold,
            ttl_seconds=cfg.redis.semantic_cache_ttl_seconds,
        )
        checkpoints = PostgresCheckpointStore(cfg.postgres.dsn)
        checkpoints.ensure_schema()

        effective_cascade = cascade_client
        if effective_cascade is None and os.getenv("EVOGRAPH_AUTO_DETECT_LLM", "true").lower() in {
            "1",
            "true",
            "yes",
        }:
            effective_cascade = auto_detect_cascade_client(cfg.serving)

        query_service = HotPathQueryService(
            uow_factory=uow_factory,
            embedder=embedder,
            cache=cache,
            cascade_client=effective_cascade,
        )
        agent = (
            IngestionAgent(
                parser=StructuredTextParser(),
                cascade_client=effective_cascade,
                uow_factory=uow_factory,
                command_manager=cmd_mgr,
                checkpoint_store=checkpoints,
                embedder=embedder,
            )
            if effective_cascade is not None
            else None
        )
        return cls(
            config=cfg,
            uow_factory=uow_factory,
            command_manager=cmd_mgr,
            query_service=query_service,
            stream_queue=queue,
            checkpoint_store=checkpoints,
            embedder=embedder,
            ingestion_agent=agent,
            store_mode="live_neo4j_redis_postgres",
        )

    @classmethod
    def build_local_seeded(
        cls,
        config: EvoGraphConfig | None = None,
        cascade_client: CascadeRouterClient | None = None,
        *,
        auto_detect_llm: bool = False,
        prefer_neural_embedder: bool = False,
    ) -> AppContainer:
        """Create an immediately runnable container seeded with Golden 30 + indexed PDF chunks."""
        cfg = config or load_config()
        store = InMemoryGraphStore()

        def uow_factory() -> AbstractUnitOfWork:
            return InMemoryUnitOfWork(store)

        embedder = _select_embedder(cfg.neo4j.embedding_dim, prefer_neural=prefer_neural_embedder)
        cmd_mgr = CommandManager(uow_factory)
        seed_golden_corpus(
            uow_factory=uow_factory,
            command_manager=cmd_mgr,
            embedder=embedder,
        )
        _load_indexed_pdf_chunks(uow_factory)

        effective_cascade = cascade_client
        if effective_cascade is None and auto_detect_llm:
            effective_cascade = auto_detect_cascade_client(cfg.serving)

        checkpoints = InMemoryCheckpointStore()
        queue = InMemoryStreamQueue(stream_key=cfg.redis.ingestion_stream_key)
        query_service = HotPathQueryService(
            uow_factory=uow_factory,
            embedder=embedder,
            cascade_client=effective_cascade,
        )
        agent = (
            IngestionAgent(
                parser=StructuredTextParser(),
                cascade_client=effective_cascade,
                uow_factory=uow_factory,
                command_manager=cmd_mgr,
                checkpoint_store=checkpoints,
                embedder=embedder,
            )
            if effective_cascade is not None
            else None
        )
        return cls(
            config=cfg,
            uow_factory=uow_factory,
            command_manager=cmd_mgr,
            query_service=query_service,
            stream_queue=queue,
            checkpoint_store=checkpoints,
            embedder=embedder,
            ingestion_agent=agent,
            store_mode="in_memory_seeded",
        )


def build_health_payload(config: EvoGraphConfig) -> dict[str, Any]:
    """Return service health metadata decoupled from the ASGI framework."""
    return {
        "status": "ok",
        "service": config.app.name,
        "version": __version__,
        "env": config.app.env,
        "domains": config.domains,
    }


def create_app(
    config: EvoGraphConfig | None = None,
    container: AppContainer | None = None,
) -> FastAPI:
    """Construct the FastAPI Hot Path Gateway with REST, WebSocket, PDF upload, & Metrics."""
    if container is not None:
        active_container = container
    elif os.getenv("EVOGRAPH_USE_LIVE_STORES", "").lower() in {"1", "true", "yes"}:
        active_container = AppContainer.build_live(config=config)
    else:
        in_pytest = bool(os.getenv("PYTEST_CURRENT_TEST"))
        auto_llm = not in_pytest and os.getenv("EVOGRAPH_AUTO_DETECT_LLM", "true").lower() in {
            "1",
            "true",
            "yes",
        }
        active_container = AppContainer.build_local_seeded(
            config=config,
            auto_detect_llm=auto_llm,
            prefer_neural_embedder=not in_pytest,
        )
    cfg = active_container.config
    configure_logging(cfg.app.log_level)
    init_telemetry(cfg.observability)

    registry = CollectorRegistry()
    g_queries = Gauge(
        "evograph_hot_path_queries_total", "Total Hot Path queries", registry=registry
    )
    g_blocked = Gauge("evograph_guardrail_blocks_total", "Blocked queries", registry=registry)
    g_cache_rate = Gauge(
        "evograph_semantic_cache_hit_rate", "Semantic cache hit rate", registry=registry
    )

    @contextlib.asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        stop_event = asyncio.Event()

        async def _worker_loop() -> None:
            while not stop_event.is_set():
                with contextlib.suppress(Exception):
                    await drain_ingestion_queue_once(active_container)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop_event.wait(), timeout=2.0)

        bg_task = asyncio.create_task(_worker_loop())
        try:
            yield
        finally:
            stop_event.set()
            bg_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await bg_task

    app = FastAPI(
        title=cfg.app.name,
        version=__version__,
        description="EvoGraph Hot Path Query & Research-Evolution GraphRAG Gateway",
        lifespan=_lifespan,
    )
    app.state.container = active_container

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    rate_limit_max = int(os.getenv("EVOGRAPH_RATE_LIMIT_PER_MIN", "180"))
    rate_limiter = SlidingWindowRateLimiter(max_requests=rate_limit_max, window_seconds=60.0)
    app.state.rate_limiter = rate_limiter

    @app.middleware("http")
    async def rate_limit_middleware(
        request: Request,
        call_next: Callable[[Request], Any],
    ) -> Response:
        if request.url.path in {"/health", "/metrics"}:
            resp: Response = await call_next(request)
            return resp
        client_ip = request.client.host if request.client else "unknown"
        allowed, remaining, reset_s = rate_limiter.check(client_ip)
        if not allowed:
            denied = JSONResponse(
                status_code=429,
                content={"detail": f"Rate limit exceeded. Retry in {reset_s}s."},
            )
            attach_rate_limit_headers(
                denied, limit=rate_limiter.max_requests, remaining=0, reset_seconds=reset_s
            )
            return denied
        response: Response = await call_next(request)
        attach_rate_limit_headers(
            response, limit=rate_limiter.max_requests, remaining=remaining, reset_seconds=reset_s
        )
        return response

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return build_health_payload(cfg)

    @app.get("/api/v1/status")
    async def runtime_status() -> dict[str, Any]:
        return active_container.runtime_status()

    @app.get("/metrics")
    async def metrics() -> Response:
        stats = active_container.query_service.telemetry_summary()
        g_queries.set(stats["total_queries"])
        g_blocked.set(stats["blocked_queries"])
        g_cache_rate.set(stats["semantic_cache"]["hit_rate"])
        return Response(content=generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/api/v1/query", response_model=QueryResponse)
    async def query_graph(req: QueryRequest) -> QueryResponse:
        return await active_container.query_service.execute(req)

    @app.websocket("/api/v1/ws/query")
    async def ws_query_graph(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            raw = await websocket.receive_json()
            req = QueryRequest.model_validate(raw)
            async for event in active_container.query_service.stream_execute(req):
                await websocket.send_json(event)
            await websocket.close()
        except WebSocketDisconnect:
            return

    @app.get("/api/v1/graph")
    async def get_graph(
        domain: Domain | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
    ) -> dict[str, Any]:
        def _load_graph() -> tuple[list[GraphNode], list[EvolutionaryEdge]]:
            with active_container.uow_factory() as uow:
                ns = uow.repo.list_nodes(domain=domain)
                ns = [
                    n
                    for n in ns
                    if (year_min is None or n.year is None or n.year >= year_min)
                    and (year_max is None or n.year is None or n.year <= year_max)
                ]
                n_ids = {n.id for n in ns}
                es = [
                    e
                    for e in uow.repo.list_edges()
                    if e.source_id in n_ids and e.target_id in n_ids
                ]
                return ns, es

        nodes, edges = await asyncio.to_thread(_load_graph)

        return {
            "nodes": [
                {
                    "id": n.id,
                    "name": n.name,
                    "entity_type": n.entity_type.value,
                    "domain": n.domain.value,
                    "description": n.description,
                    "year": n.year,
                    "is_articulation": n.is_articulation,
                    "component_id": n.component_id,
                    "source_papers": n.source_papers,
                }
                for n in nodes
            ],
            "edges": [
                {
                    "id": e.id,
                    "source_id": e.source_id,
                    "target_id": e.target_id,
                    "relation_type": e.relation_type.value,
                    "confidence": e.confidence,
                    "evidence": e.evidence,
                    "is_bridge": e.is_bridge,
                    "is_cross_domain": e.is_cross_domain,
                    "source_paper": e.source_paper,
                }
                for e in edges
            ],
            "stats": {
                "node_count": len(nodes),
                "edge_count": len(edges),
                "articulation_count": sum(1 for n in nodes if n.is_articulation),
                "bridge_edge_count": sum(1 for e in edges if e.is_bridge),
                "cross_domain_edge_count": sum(1 for e in edges if e.is_cross_domain),
            },
        }

    @app.get("/api/v1/graph/shortest-path")
    async def get_shortest_path(source: str, target: str) -> dict[str, Any]:
        with active_container.uow_factory() as uow:
            nodes = uow.repo.list_nodes()
            edges = uow.repo.list_edges()
        result = find_shortest_lineage_path(source, target, nodes, edges)
        return result.model_dump(mode="json")

    @app.get("/api/v1/graph/communities")
    async def get_communities() -> dict[str, Any]:
        with active_container.uow_factory() as uow:
            nodes = uow.repo.list_nodes()
            edges = uow.repo.list_edges()
        communities = detect_research_communities(nodes, edges)
        return {
            "count": len(communities),
            "communities": [c.model_dump(mode="json") for c in communities],
        }

    @app.get("/api/v1/graph/articulation-impact")
    async def get_articulation_impact(node_id: str) -> dict[str, Any]:
        """Simulate removing a node to quantify severed bridges & split components."""
        with active_container.uow_factory() as uow:
            nodes = uow.repo.list_nodes()
            edges = uow.repo.list_edges()
        impact = simulate_articulation_removal(node_id, nodes, edges)
        return impact.model_dump(mode="json")

    @app.post("/api/v1/ingest", dependencies=[Depends(verify_write_api_key)])
    async def submit_ingestion(req: IngestSubmitRequest) -> dict[str, Any]:
        job = IngestionJob(
            job_id=f"job-{uuid.uuid4().hex[:10]}",
            paper_id=req.paper_id,
            title=req.title,
            domain_hint=req.domain_hint,
            year=req.year,
            raw_text=req.raw_text,
        )
        msg_id = await active_container.stream_queue.enqueue(job)
        return {
            "status": "queued",
            "job_id": job.job_id,
            "stream_message_id": msg_id,
            "paper_id": job.paper_id,
        }

    @app.post("/api/v1/ingest/pdf", dependencies=[Depends(verify_write_api_key)])
    async def upload_pdf_ingestion(
        file: Annotated[UploadFile, File(...)],
        domain_hint: Annotated[Domain, Form()] = Domain.CROSS_DOMAIN,
        year: Annotated[int | None, Form()] = None,
    ) -> dict[str, Any]:
        """Accept a real PDF upload (<=25 MiB), extract clean text, and enqueue onto streams."""
        filename = file.filename or "uploaded_paper.pdf"
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only .pdf files are supported.")
        raw_bytes = await file.read()
        if len(raw_bytes) > MAX_PDF_UPLOAD_BYTES:
            max_mb = MAX_PDF_UPLOAD_BYTES // (1024 * 1024)
            raise HTTPException(
                status_code=413,
                detail=f"PDF exceeds maximum upload size ({max_mb} MB).",
            )
        if not raw_bytes.startswith(b"%PDF"):
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid PDF.")

        try:
            import fitz

            with fitz.open(stream=raw_bytes, filetype="pdf") as doc:
                page_count = len(doc)
                extracted = "\n\n".join(
                    clean_pdf_page_text(doc[i].get_text()) for i in range(min(12, page_count))
                )
        except ImportError:
            import re as _re

            # Lightweight pure-Python fallback for minimal CPU environments without PyMuPDF.
            page_count = max(1, raw_bytes.count(b"/Type /Page") - raw_bytes.count(b"/Type /Pages"))
            decoded = raw_bytes.decode("latin-1", errors="ignore")
            paren_runs = _re.findall(r"\(([^()\\]{4,400})\)", decoded)
            extracted = clean_pdf_page_text(" ".join(paren_runs)) or decoded[:4000]

        paper_id = Path(filename).stem.lower().replace(" ", "_")
        title = Path(filename).stem.replace("_", " ").title()
        heading = detect_section_heading(extracted, default="Abstract")
        job = IngestionJob(
            job_id=f"pdf-{uuid.uuid4().hex[:10]}",
            paper_id=paper_id,
            title=title,
            domain_hint=domain_hint,
            year=year,
            raw_text=f"# {heading}\n{extracted[:12000]}",
            metadata={"filename": filename, "page_count": page_count},
        )
        msg_id = await active_container.stream_queue.enqueue(job)
        return {
            "status": "queued",
            "job_id": job.job_id,
            "stream_message_id": msg_id,
            "paper_id": paper_id,
            "page_count": page_count,
            "extracted_chars": len(extracted),
        }

    @app.post("/api/v1/ingest/process-now", dependencies=[Depends(verify_write_api_key)])
    async def process_queued_ingestion_now() -> dict[str, Any]:
        """Drain queued ingestion jobs immediately into the graph, chunks, & claims stores."""
        return await drain_ingestion_queue_once(active_container)

    @app.get("/api/v1/hitl/pending")
    async def list_pending_hitl() -> dict[str, Any]:
        records = active_container.checkpoint_store.list_by_status("awaiting_hitl")
        items = []
        for rec in records:
            state = IngestionState.model_validate_json(rec.state_json)
            items.append(
                {
                    "thread_id": rec.thread_id,
                    "paper_id": state.job.paper_id,
                    "title": state.job.title,
                    "pending_items": [i.model_dump(mode="json") for i in state.pending_hitl_items],
                    "updated_at": rec.updated_at.isoformat(),
                }
            )
        return {"count": len(items), "threads": items}

    @app.post("/api/v1/hitl/{thread_id}/review", dependencies=[Depends(verify_write_api_key)])
    async def review_hitl(thread_id: str, req: HITLReviewRequest) -> dict[str, Any]:
        if active_container.ingestion_agent is None:
            raise HTTPException(
                status_code=503,
                detail="IngestionAgent is not attached in read-only demo mode.",
            )
        try:
            resumed = await active_container.ingestion_agent.resume_after_hitl(
                thread_id, req.decisions
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "thread_id": resumed.thread_id,
            "status": resumed.status.value,
            "committed_node_ids": resumed.committed_node_ids,
            "committed_edge_ids": resumed.committed_edge_ids,
        }

    @app.post("/api/v1/hitl/rollback", dependencies=[Depends(verify_write_api_key)])
    async def rollback_last_mutation() -> dict[str, Any]:
        if not active_container.command_manager.can_undo:
            raise HTTPException(status_code=400, detail="No committed mutations available to undo.")
        undone = active_container.command_manager.undo_last()
        return {"status": "rolled_back", "undone_commands": undone}

    # In-memory cache for expensive Track 1–5 ablation sweeps so Telemetry view loads instantly.
    telemetry_cache: dict[str, Any] = {"ts": 0.0, "payload": None}

    async def _run_single_benchmark60_question(
        q: Any,
        *,
        mode: str,
    ) -> dict[str, Any]:
        if mode == "fast":
            # Fast mode (~2-3s total): runs real live Neo4j + embedder retrieval + deterministic
            # synthesis + grounding verification without blocking single-GPU Ollama for 5 minutes.
            from evograph.api.service import _synthesize_natural_language_answer
            from evograph.retrieval.retrievers import build_retriever

            def _eval_fast() -> dict[str, Any]:
                retriever = build_retriever("bridge_aware", k_hop=2)
                with active_container.uow_factory() as uow:
                    ret = retriever.retrieve(
                        q.question, uow.repo, active_container.embedder, top_k=4
                    )
                out = _synthesize_natural_language_answer(q.question, ret)
                g = active_container.query_service.grounding_verifier.verify(
                    out,
                    ret.nodes,
                    ret.edges,
                    retrieved_chunks=ret.chunks,
                    retrieved_claims=ret.claims,
                )
                return {
                    "answer": out.answer,
                    "citations_count": len(out.citations),
                    "grounding_score": g.grounding_score,
                    "is_grounded": g.is_grounded,
                    "verification_method": g.verification_method,
                }

            return await asyncio.to_thread(_eval_fast)

        resp = await active_container.query_service.execute(
            QueryRequest(
                query=q.question,
                strategy="bridge_aware",
                k_hop=2,
                bypass_cache=True,
            )
        )
        return {
            "answer": resp.answer,
            "citations_count": len(resp.citations),
            "grounding_score": resp.grounding.grounding_score if resp.grounding else 0.0,
            "is_grounded": bool(resp.grounding and resp.grounding.is_grounded),
            "verification_method": (
                resp.grounding.verification_method if resp.grounding else ""
            ),
        }

    @app.post("/api/v1/eval/benchmark60")
    async def run_benchmark60_eval(mode: str = "fast") -> dict[str, Any]:
        """Run the live 60-question benchmark (`mode=fast` ~2-3s or `mode=live_llm` full GPU)."""
        import re as _re
        import time as _time

        raw_re = _re.compile(
            r"\b(EXTENDS_METHOD|REFUTES_CLAIM|ADAPTS_THEORY_FROM|BRIDGES_TO|USES_METHOD|EVALUATES_ON)\b"
        )
        t0 = _time.perf_counter()
        ans_grounded = 0
        ans_total = 0
        unans_abstained = 0
        unans_total = 0
        raw_leakage = 0
        scores: list[float] = []
        by_category: dict[str, dict[str, int]] = {}

        for q in EXPANDED_BENCHMARK_QUESTIONS:
            cat_stats = by_category.setdefault(q.category, {"total": 0, "passed": 0})
            cat_stats["total"] += 1
            res = await _run_single_benchmark60_question(q, mode=mode)
            if raw_re.search(res["answer"]):
                raw_leakage += 1
            scores.append(float(res["grounding_score"]))
            if q.unanswerable:
                unans_total += 1
                if res["verification_method"] == "abstention_pass":
                    unans_abstained += 1
                    cat_stats["passed"] += 1
            else:
                ans_total += 1
                if res["citations_count"] > 0 and res["is_grounded"]:
                    ans_grounded += 1
                    cat_stats["passed"] += 1

        elapsed_ms = round((_time.perf_counter() - t0) * 1000.0, 2)
        return {
            "mode": mode,
            "total_questions": len(EXPANDED_BENCHMARK_QUESTIONS),
            "answerable_total": ans_total,
            "answerable_grounded": ans_grounded,
            "answerable_grounding_rate": round(ans_grounded / max(ans_total, 1), 4),
            "unanswerable_total": unans_total,
            "unanswerable_abstained": unans_abstained,
            "abstention_accuracy": round(unans_abstained / max(unans_total, 1), 4),
            "raw_enum_leakage_count": raw_leakage,
            "avg_grounding_score": round(sum(scores) / max(len(scores), 1), 4),
            "total_latency_ms": elapsed_ms,
            "by_category": [
                {
                    "category": cat,
                    "passed": stats["passed"],
                    "total": stats["total"],
                    "pass_rate": round(stats["passed"] / max(stats["total"], 1), 4),
                }
                for cat, stats in sorted(by_category.items())
            ],
        }

    @app.get("/api/v1/eval/benchmark60/stream")
    async def stream_benchmark60_eval(request: Request, mode: str = "fast") -> StreamingResponse:
        """Stream live per-question SSE progress for 60-Q eval with instant cancellation."""
        import re as _re
        import time as _time

        raw_re = _re.compile(
            r"\b(EXTENDS_METHOD|REFUTES_CLAIM|ADAPTS_THEORY_FROM|BRIDGES_TO|USES_METHOD|EVALUATES_ON)\b"
        )

        async def _event_gen() -> AsyncIterator[str]:
            t0 = _time.perf_counter()
            total = len(EXPANDED_BENCHMARK_QUESTIONS)
            ans_grounded = 0
            ans_total = 0
            unans_abstained = 0
            unans_total = 0
            raw_leakage = 0
            scores: list[float] = []
            by_category: dict[str, dict[str, int]] = {}

            for idx, q in enumerate(EXPANDED_BENCHMARK_QUESTIONS, start=1):
                if await request.is_disconnected():
                    return
                cat_stats = by_category.setdefault(q.category, {"total": 0, "passed": 0})
                cat_stats["total"] += 1
                res = await _run_single_benchmark60_question(q, mode=mode)
                if raw_re.search(res["answer"]):
                    raw_leakage += 1
                scores.append(float(res["grounding_score"]))
                passed = False
                if q.unanswerable:
                    unans_total += 1
                    if res["verification_method"] == "abstention_pass":
                        unans_abstained += 1
                        cat_stats["passed"] += 1
                        passed = True
                else:
                    ans_total += 1
                    if res["citations_count"] > 0 and res["is_grounded"]:
                        ans_grounded += 1
                        cat_stats["passed"] += 1
                        passed = True

                progress_evt = {
                    "type": "progress",
                    "completed": idx,
                    "total": total,
                    "category": q.category,
                    "passed": passed,
                }
                yield f"data: {json.dumps(progress_evt)}\n\n"

            elapsed_ms = round((_time.perf_counter() - t0) * 1000.0, 2)
            summary = {
                "mode": mode,
                "total_questions": total,
                "answerable_total": ans_total,
                "answerable_grounded": ans_grounded,
                "answerable_grounding_rate": round(ans_grounded / max(ans_total, 1), 4),
                "unanswerable_total": unans_total,
                "unanswerable_abstained": unans_abstained,
                "abstention_accuracy": round(unans_abstained / max(unans_total, 1), 4),
                "raw_enum_leakage_count": raw_leakage,
                "avg_grounding_score": round(sum(scores) / max(len(scores), 1), 4),
                "total_latency_ms": elapsed_ms,
                "by_category": [
                    {
                        "category": cat,
                        "passed": stats["passed"],
                        "total": stats["total"],
                        "pass_rate": round(stats["passed"] / max(stats["total"], 1), 4),
                    }
                    for cat, stats in sorted(by_category.items())
                ],
            }
            yield f"data: {json.dumps({'type': 'complete', 'result': summary})}\n\n"

        return StreamingResponse(_event_gen(), media_type="text/event-stream")

    @app.get("/api/v1/telemetry/ablations")
    async def get_telemetry_and_ablations(refresh: bool = False) -> dict[str, Any]:
        import time as _time

        now = _time.monotonic()
        cached_payload = telemetry_cache.get("payload")
        if (
            not refresh
            and cached_payload is not None
            and (now - float(telemetry_cache["ts"])) < 300.0
        ):
            # Always return fresh live hot_path counters while reusing cached Track 1–5 ablations.
            return {
                **cached_payload,
                "hot_path": active_container.query_service.telemetry_summary(),
            }

        def _compute_ablations() -> dict[str, Any]:
            with active_container.uow_factory() as uow:
                track1 = run_track1_retrieval_sweep(uow.repo, embedder=active_container.embedder)
            track2 = build_track2_experiment_matrix()
            track3 = evaluate_track3_moe_routing_comparison()
            track4 = [
                {"config_name": name, **spec.model_dump()}
                for name, spec in build_track4_sweep_configs().items()
            ]
            track5 = run_track5_entity_resolution_sweep()

            persisted_artifacts: dict[str, Any] = {}
            exp_candidates = [
                _REPO_ROOT / "data" / "experiments",
                Path.cwd() / "data" / "experiments",
                Path("/app/data/experiments"),
            ]
            exp_dir = next((d for d in exp_candidates if d.exists()), None)
            if exp_dir is not None:
                for name in (
                    "live_benchmarks_exact.json",
                    "live_triton_fsdp2_exact.json",
                    "live_benchmark60_postfix.json",
                    "bootstrap_summary.json",
                    "experiments_summary.json",
                    "locust_benchmark_summary.json",
                ):
                    p = exp_dir / name
                    if p.exists():
                        with contextlib.suppress(Exception):
                            persisted_artifacts[name] = json.loads(
                                p.read_text(encoding="utf-8-sig")
                            )

            return {
                "track1_retrieval_topology": [r.model_dump() for r in track1],
                "track2_kernels_fsdp2": [r.model_dump() for r in track2],
                "track3_moe_routing": [r.model_dump() for r in track3],
                "track4_vllm_serving": track4,
                "track5_extraction_rails": [r.model_dump() for r in track5],
                "persisted_artifacts": persisted_artifacts,
            }

        computed = await asyncio.to_thread(_compute_ablations)
        telemetry_cache["ts"] = _time.monotonic()
        telemetry_cache["payload"] = computed
        return {
            "hot_path": active_container.query_service.telemetry_summary(),
            **computed,
        }

    return app
