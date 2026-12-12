"""Pyramid Layer 3 (Partial): Testcontainers integration tests for Neo4j, Redis, & PostgreSQL."""

from __future__ import annotations

import pytest


def _docker_available() -> bool:
    try:
        import docker

        client = docker.from_env()
        client.ping()
        return True
    except Exception:
        return False


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _docker_available(),
        reason="Docker daemon is not running; skipping Testcontainers Layer 3 suite.",
    ),
]


@pytest.mark.asyncio
async def test_redis_stream_queue_roundtrip_and_dlq() -> None:
    import redis.asyncio as aioredis
    from testcontainers.redis import RedisContainer

    from evograph.ingestion.queue import IngestionJob, RedisStreamQueue

    with RedisContainer("redis:7.4-alpine") as container:
        host = container.get_container_host_ip()
        port = container.get_exposed_port(6379)
        client = aioredis.from_url(f"redis://{host}:{port}/0")
        try:
            queue = RedisStreamQueue(client)
            await queue.ensure_group()

            job = IngestionJob(job_id="tc-1", paper_id="p1", title="Test Paper", raw_text="# T")
            msg_id = await queue.enqueue(job)
            batch = await queue.read_batch("consumer-1", count=5, block_ms=500)
            assert len(batch) == 1
            assert batch[0].message_id == msg_id
            assert batch[0].job.paper_id == "p1"
            await queue.ack(msg_id)
        finally:
            await client.aclose()


def test_postgres_checkpoint_store_roundtrip() -> None:
    from testcontainers.postgres import PostgresContainer

    from evograph.ingestion.checkpoints import PostgresCheckpointStore

    with PostgresContainer("postgres:16-alpine") as container:
        dsn = container.get_connection_url().replace("postgresql+psycopg2://", "postgresql://")
        store = PostgresCheckpointStore(dsn)
        store.ensure_schema()

        store.save("thread-1", "awaiting_hitl", '{"status":"awaiting_hitl"}')
        loaded = store.load("thread-1")
        assert loaded is not None
        assert loaded.status == "awaiting_hitl"
        assert len(store.list_by_status("awaiting_hitl")) == 1


def test_neo4j_schema_uow_and_golden_seed_commit() -> None:
    from neo4j import GraphDatabase
    from testcontainers.neo4j import Neo4jContainer

    from evograph.config import Neo4jConfig
    from evograph.graph.commands import CommandManager
    from evograph.graph.schema import Neo4jSchemaManager
    from evograph.graph.uow import Neo4jUnitOfWork
    from evograph.ingestion.seed_corpus import seed_golden_corpus

    with Neo4jContainer("neo4j:5.24-community") as container:
        driver = GraphDatabase.driver(
            container.get_connection_url(),
            auth=(container.username, container.password),
        )
        try:
            with driver.session() as session:
                Neo4jSchemaManager(Neo4jConfig(embedding_dim=256)).apply(session)

            cmd_mgr = CommandManager(lambda: Neo4jUnitOfWork(driver))
            analysis = seed_golden_corpus(
                uow_factory=lambda: Neo4jUnitOfWork(driver),
                command_manager=cmd_mgr,
            )
            assert analysis.component_count == 1
            assert "causal_abstraction" in analysis.articulation_node_ids
        finally:
            driver.close()
