"""Bootstrap live Docker Neo4j, Redis, and PostgreSQL backing stores for EvoGraph.

1. Applies idempotent Neo4j 5.24 schema DDL (constraints, range indexes, native vector index).
2. Seeds the Golden 30-paper multi-domain graph into Neo4j via Neo4jUnitOfWork + CommandManager
   and runs Tarjan structural tagging (articulation nodes + bridge edges).
3. Initializes PostgreSQL `ingestion_checkpoints` table and verifies roundtrip persistence.
4. Initializes Redis Streams consumer group and verifies RedisSemanticCache roundtrip.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import redis.asyncio as aioredis
from neo4j import GraphDatabase

from evograph.config import load_config
from evograph.graph import CommandManager, Neo4jSchemaManager, Neo4jUnitOfWork
from evograph.ingestion import (
    CharNgramHashEmbedder,
    IngestionJob,
    PostgresCheckpointStore,
    RedisStreamQueue,
    seed_golden_corpus,
)
from evograph.retrieval import RedisSemanticCache


def _wait_for_neo4j(uri: str, user: str, password: str, timeout_s: int = 90) -> None:
    deadline = time.time() + timeout_s
    last_err: Exception | None = None
    while time.time() < deadline:
        try:
            driver = GraphDatabase.driver(uri, auth=(user, password))
            driver.verify_connectivity()
            driver.close()
            return
        except Exception as exc:
            last_err = exc
            time.sleep(2.0)
    raise RuntimeError(f"Neo4j did not become ready within {timeout_s}s: {last_err}")


async def _verify_redis(redis_url: str, stream_key: str, group: str) -> dict[str, object]:
    client = aioredis.from_url(redis_url)
    try:
        pong = await client.ping()
        queue = RedisStreamQueue(client, stream_key=stream_key, consumer_group=group)
        await queue.ensure_group()
        job = IngestionJob(
            job_id="bootstrap-ping",
            paper_id="ping_paper",
            title="Bootstrap Connectivity Probe",
            raw_text="# Abstract\nConnectivity probe.",
        )
        msg_id = await queue.enqueue(job)
        batch = await queue.read_batch("bootstrap-consumer", count=5, block_ms=500)
        for m in batch:
            await queue.ack(m.message_id)

        embedder = CharNgramHashEmbedder()
        cache = RedisSemanticCache(client, similarity_threshold=0.94, ttl_seconds=120)
        q_vec = embedder.embed("How does Activation Patching relate to Causal Abstraction?")
        await cache.set("bootstrap probe", q_vec, {"status": "ok"})
        cached = await cache.get(q_vec)
        return {
            "ping": bool(pong),
            "stream_msg_id": msg_id,
            "consumed_and_acked": len(batch),
            "semantic_cache_hit": cached is not None,
        }
    finally:
        await client.aclose()


def main() -> None:
    cfg = load_config()
    print(f"[1/4] Waiting for Neo4j at {cfg.neo4j.uri}...")
    _wait_for_neo4j(cfg.neo4j.uri, cfg.neo4j.user, cfg.neo4j.password)

    driver = GraphDatabase.driver(cfg.neo4j.uri, auth=(cfg.neo4j.user, cfg.neo4j.password))
    try:
        with driver.session(database=cfg.neo4j.database) as session:
            ddl_count = Neo4jSchemaManager(cfg.neo4j).apply(session)
        print(f"      Applied {ddl_count} idempotent Neo4j DDL statements.")

        def uow_factory() -> Neo4jUnitOfWork:
            return Neo4jUnitOfWork(driver, database=cfg.neo4j.database)

        embedder = CharNgramHashEmbedder(dim=cfg.neo4j.embedding_dim)
        analysis = seed_golden_corpus(
            uow_factory=uow_factory,
            command_manager=CommandManager(uow_factory),
            embedder=embedder,
        )
        with uow_factory() as uow:
            node_count = len(uow.repo.list_nodes())
            edge_count = len(uow.repo.list_edges())
        print(
            f"[2/4] Neo4j Golden 30 Graph seeded: nodes={node_count}, edges={edge_count}, "
            f"components={analysis.component_count}, "
            f"articulations={len(analysis.articulation_node_ids)}, "
            f"bridges={len(analysis.bridge_edge_ids)}, "
            f"cross_domain={len(analysis.cross_domain_edge_ids)}"
        )
    finally:
        driver.close()

    print(
        f"[3/4] Provisioning PostgreSQL checkpoint store at "
        f"{cfg.postgres.host}:{cfg.postgres.port}..."
    )
    pg_store = PostgresCheckpointStore(cfg.postgres.dsn)
    pg_store.ensure_schema()
    pg_store.save("bootstrap-probe", "committed", '{"bootstrap": true}')
    loaded = pg_store.load("bootstrap-probe")
    assert loaded is not None and loaded.status == "committed"
    pg_store.delete("bootstrap-probe")
    print("      PostgreSQL ingestion_checkpoints schema + JSONB roundtrip verified.")

    print(f"[4/4] Verifying Redis Streams + Semantic Cache at {cfg.redis.url}...")
    redis_summary = asyncio.run(
        _verify_redis(
            cfg.redis.url,
            cfg.redis.ingestion_stream_key,
            cfg.redis.ingestion_consumer_group,
        )
    )
    print(f"      Redis verified: {redis_summary}")

    summary_path = Path("data/experiments/bootstrap_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(
            {
                "neo4j": {
                    "ddl_applied": ddl_count,
                    "nodes": node_count,
                    "edges": edge_count,
                    "components": analysis.component_count,
                    "articulation_nodes": sorted(analysis.articulation_node_ids),
                    "bridge_edge_count": len(analysis.bridge_edge_ids),
                    "cross_domain_edge_count": len(analysis.cross_domain_edge_ids),
                },
                "postgres": {"schema_ready": True, "roundtrip_ok": True},
                "redis": redis_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved bootstrap summary -> {summary_path}")


if __name__ == "__main__":
    main()
