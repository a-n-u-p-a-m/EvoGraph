"""Re-embed all live Neo4j (:Entity) and (:Chunk) nodes with the active neural embedder.

Ensures Neo4j's 1024-dim HNSW vector indexes (`entity_embedding_idx`, `chunk_embedding_idx`)
live in the exact same embedding space as runtime queries (e.g. Ollama `mxbai-embed-large`).
Also idempotently upserts curated `GOLDEN_QUANTITATIVE_CLAIMS`.
"""

from __future__ import annotations

import os
import sys

import httpx
from neo4j import GraphDatabase

from evograph.config import load_config
from evograph.graph import Neo4jSchemaManager, Neo4jUnitOfWork
from evograph.ingestion.embeddings import EmbeddingProvider, OllamaEmbedder
from evograph.ingestion.seed_corpus import GOLDEN_QUANTITATIVE_CLAIMS


def _detect_ollama_embedder(dim: int) -> EmbeddingProvider:
    base_url = os.getenv("EVOGRAPH_OLLAMA_EMBED_URL", "http://127.0.0.1:11434").rstrip("/")
    with httpx.Client(timeout=3.0, trust_env=False) as client:
        resp = client.get(f"{base_url}/api/tags")
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", [])]

    preferred = ("mxbai-embed-large", "bge-large", "nomic-embed-text")
    chosen = next(
        (m for pref in preferred for m in models if m.startswith(pref)),
        None,
    )
    if chosen is None:
        raise RuntimeError(f"No Ollama embedding model found at {base_url}; available={models}")
    return OllamaEmbedder(base_url=base_url, model=chosen, dim=dim)


def main() -> int:
    cfg = load_config()
    embedder = _detect_ollama_embedder(cfg.neo4j.embedding_dim)
    embedder_label = getattr(embedder, "model_name", type(embedder).__name__)
    print(f"Using embedder: {type(embedder).__name__} ({embedder_label}, dim={embedder.dimension})")

    driver = GraphDatabase.driver(cfg.neo4j.uri, auth=(cfg.neo4j.user, cfg.neo4j.password))
    driver.verify_connectivity()

    with driver.session(database=cfg.neo4j.database) as session:
        Neo4jSchemaManager(cfg.neo4j).apply(session)

    with Neo4jUnitOfWork(driver, database=cfg.neo4j.database) as uow:
        nodes = uow.repo.list_nodes()
        chunks = uow.repo.list_chunks()

        for node in nodes:
            text = f"{node.name} {node.entity_type.value} {node.domain.value} {node.description}"
            node.embedding = embedder.embed(text)
            uow.repo.upsert_node(node)

        for chunk in chunks:
            text = f"{chunk.paper_title} {chunk.section_heading} {chunk.text}"
            chunk.embedding = embedder.embed(text)
            uow.repo.upsert_chunk(chunk)

        for claim in GOLDEN_QUANTITATIVE_CLAIMS:
            uow.repo.upsert_claim(claim)

        total_claims = len(uow.repo.list_claims())
        uow.commit()

    driver.close()
    print(
        f"Re-embedded {len(nodes)} entities & {len(chunks)} chunks with {embedder_label}; "
        f"live Neo4j now has {total_claims} quantitative claims."
    )
    return 0


if __name__ == "__main__":
    os.environ.setdefault("EVOGRAPH_OLLAMA_EMBED_URL", "http://127.0.0.1:11434")
    sys.exit(main())
