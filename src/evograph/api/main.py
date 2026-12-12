"""Async FastAPI Gateway: Hot Path Q&A, WebSockets, Graph Explorer, PDF Upload, HITL, & Metrics."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Gauge, generate_latest
from pydantic import BaseModel, Field

from evograph import __version__
from evograph.api.service import HotPathQueryService, QueryRequest, QueryResponse
from evograph.config import EvoGraphConfig, load_config
from evograph.graph.commands import CommandManager
from evograph.graph.ontology import Domain, PaperChunk
from evograph.graph.repository import InMemoryGraphStore
from evograph.graph.uow import AbstractUnitOfWork, InMemoryUnitOfWork, Neo4jUnitOfWork
from evograph.ingestion.agent import IngestionAgent
from evograph.ingestion.checkpoints import (
    CheckpointStore,
    InMemoryCheckpointStore,
    PostgresCheckpointStore,
)
from evograph.ingestion.embeddings import CharNgramHashEmbedder, EmbeddingProvider
from evograph.ingestion.parser import StructuredTextParser
from evograph.ingestion.queue import (
    IngestionJob,
    IngestionStreamQueue,
    InMemoryStreamQueue,
    RedisStreamQueue,
)
from evograph.ingestion.seed_corpus import seed_golden_corpus
from evograph.ingestion.stages import HITLDecision, IngestionState
from evograph.ingestion.track5_eval import run_track5_entity_resolution_sweep
from evograph.retrieval.communities import (
    detect_research_communities,
    find_shortest_lineage_path,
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
) -> int:
    """Hydrate indexed arXiv PDF chunks into the repository when present on disk."""
    if not chunks_path.exists():
        return 0
    try:
        raw_items = json.loads(chunks_path.read_text(encoding="utf-8"))
        with uow_factory() as uow:
            for item in raw_items:
                uow.repo.upsert_chunk(PaperChunk.model_validate(item))
            uow.commit()
        return len(raw_items)
    except Exception:
        return 0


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
    ) -> None:
        self.config = config
        self.uow_factory = uow_factory
        self.command_manager = command_manager
        self.query_service = query_service
        self.stream_queue = stream_queue
        self.checkpoint_store = checkpoint_store
        self.embedder = embedder
        self.ingestion_agent = ingestion_agent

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

        embedder = CharNgramHashEmbedder(dim=cfg.neo4j.embedding_dim)
        cmd_mgr = CommandManager(uow_factory)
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
        )

    @classmethod
    def build_local_seeded(
        cls,
        config: EvoGraphConfig | None = None,
        cascade_client: CascadeRouterClient | None = None,
    ) -> AppContainer:
        """Create an immediately runnable container seeded with Golden 30 + indexed PDF chunks."""
        cfg = config or load_config()
        store = InMemoryGraphStore()

        def uow_factory() -> AbstractUnitOfWork:
            return InMemoryUnitOfWork(store)

        embedder = CharNgramHashEmbedder()
        cmd_mgr = CommandManager(uow_factory)
        seed_golden_corpus(
            uow_factory=uow_factory,
            command_manager=cmd_mgr,
            embedder=embedder,
        )
        _load_indexed_pdf_chunks(uow_factory)

        checkpoints = InMemoryCheckpointStore()
        queue = InMemoryStreamQueue(stream_key=cfg.redis.ingestion_stream_key)
        query_service = HotPathQueryService(
            uow_factory=uow_factory,
            embedder=embedder,
            cascade_client=cascade_client,
        )
        agent = (
            IngestionAgent(
                parser=StructuredTextParser(),
                cascade_client=cascade_client,
                uow_factory=uow_factory,
                command_manager=cmd_mgr,
                checkpoint_store=checkpoints,
                embedder=embedder,
            )
            if cascade_client is not None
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
        active_container = AppContainer.build_local_seeded(config=config)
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

    app = FastAPI(
        title=cfg.app.name,
        version=__version__,
        description="EvoGraph Hot Path Query & Research-Evolution GraphRAG Gateway",
    )
    app.state.container = active_container

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return build_health_payload(cfg)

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
        with active_container.uow_factory() as uow:
            nodes = uow.repo.list_nodes(domain=domain)
            nodes = [
                n
                for n in nodes
                if (year_min is None or n.year is None or n.year >= year_min)
                and (year_max is None or n.year is None or n.year <= year_max)
            ]
            node_ids = {n.id for n in nodes}
            edges = [
                e
                for e in uow.repo.list_edges()
                if e.source_id in node_ids and e.target_id in node_ids
            ]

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

    @app.post("/api/v1/ingest")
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

    @app.post("/api/v1/ingest/pdf")
    async def upload_pdf_ingestion(
        file: Annotated[UploadFile, File(...)],
        domain_hint: Annotated[Domain, Form()] = Domain.CROSS_DOMAIN,
        year: Annotated[int | None, Form()] = None,
    ) -> dict[str, Any]:
        """Accept a real PDF upload, extract text via PyMuPDF, and enqueue onto Redis Streams."""
        filename = file.filename or "uploaded_paper.pdf"
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only .pdf files are supported.")
        raw_bytes = await file.read()
        if not raw_bytes.startswith(b"%PDF"):
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid PDF.")

        try:
            import fitz

            with fitz.open(stream=raw_bytes, filetype="pdf") as doc:
                page_count = len(doc)
                extracted = "\n\n".join(doc[i].get_text() for i in range(min(12, page_count)))
        except ImportError as exc:
            raise HTTPException(
                status_code=503, detail="PyMuPDF (fitz) is required for PDF upload parsing."
            ) from exc

        paper_id = Path(filename).stem.lower().replace(" ", "_")
        title = Path(filename).stem.replace("_", " ").title()
        job = IngestionJob(
            job_id=f"pdf-{uuid.uuid4().hex[:10]}",
            paper_id=paper_id,
            title=title,
            domain_hint=domain_hint,
            year=year,
            raw_text=f"# Abstract\n{extracted[:12000]}",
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

    @app.post("/api/v1/hitl/{thread_id}/review")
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

    @app.post("/api/v1/hitl/rollback")
    async def rollback_last_mutation() -> dict[str, Any]:
        if not active_container.command_manager.can_undo:
            raise HTTPException(status_code=400, detail="No committed mutations available to undo.")
        undone = active_container.command_manager.undo_last()
        return {"status": "rolled_back", "undone_commands": undone}

    @app.get("/api/v1/telemetry/ablations")
    async def get_telemetry_and_ablations() -> dict[str, Any]:
        with active_container.uow_factory() as uow:
            track1 = run_track1_retrieval_sweep(uow.repo, embedder=active_container.embedder)
        track2 = build_track2_experiment_matrix()
        track3 = evaluate_track3_moe_routing_comparison()
        track4 = [
            {"config_name": name, **spec.model_dump()}
            for name, spec in build_track4_sweep_configs().items()
        ]
        track5 = run_track5_entity_resolution_sweep()
        return {
            "hot_path": active_container.query_service.telemetry_summary(),
            "track1_retrieval_topology": [r.model_dump() for r in track1],
            "track2_kernels_fsdp2": [r.model_dump() for r in track2],
            "track3_moe_routing": [r.model_dump() for r in track3],
            "track4_vllm_serving": track4,
            "track5_extraction_rails": [r.model_dump() for r in track5],
        }

    return app
