"""Chunk all downloaded arXiv PDFs into section-aware PaperChunks linked to EvoGraph entities.

Writes a portable `data/experiments/pdf_chunks_index.json` (auto-loaded by local FastAPI) AND
upserts `(:Chunk)` nodes + `(:Entity)-[:MENTIONED_IN]->(:Chunk)` edges into live Neo4j if running.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import fitz
from neo4j import GraphDatabase

from evograph.config import load_config
from evograph.graph import Neo4jSchemaManager, Neo4jUnitOfWork, PaperChunk
from evograph.ingestion import CharNgramHashEmbedder, build_golden_30_paper_corpus

_WS_RE = re.compile(r"\s+")
_HEADING_RE = re.compile(
    r"^(\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{3,65}|Abstract|Introduction|Conclusion)$"
)


def _extract_chunks_from_pdf(
    pdf_path: Path,
    *,
    paper_id: str,
    paper_title: str,
    entity_ids: list[str],
    embedder: CharNgramHashEmbedder,
    max_chunks_per_paper: int = 8,
) -> list[PaperChunk]:
    chunks: list[PaperChunk] = []
    current_section = "Abstract"

    with fitz.open(pdf_path) as doc:
        # Focus on the first ~10 pages (Abstract, Intro, Method, Main Results) to skip references.
        for page_idx in range(min(10, len(doc))):
            raw_text = doc[page_idx].get_text()
            if "References" in raw_text and page_idx >= 5:
                raw_text = raw_text.split("References", 1)[0]

            paragraphs = [p.strip() for p in raw_text.split("\n\n") if p.strip()]
            for para in paragraphs:
                first_line = para.splitlines()[0].strip()
                if _HEADING_RE.match(first_line):
                    current_section = first_line[:64]
                cleaned = _WS_RE.sub(" ", para).strip()
                # Keep substantive narrative paragraphs (skip figure captions/tiny noise)
                if len(cleaned) < 220 or cleaned.lower().startswith("figure "):
                    continue
                excerpt = cleaned[:680]
                chunk_id = f"{paper_id}::p{page_idx + 1}::c{len(chunks)}"
                chunks.append(
                    PaperChunk(
                        chunk_id=chunk_id,
                        paper_id=paper_id,
                        paper_title=paper_title,
                        section_heading=current_section,
                        page_number=page_idx + 1,
                        text=excerpt,
                        entity_ids=entity_ids,
                        embedding=embedder.embed(f"{paper_title} {current_section} {excerpt}"),
                    )
                )
                if len(chunks) >= max_chunks_per_paper:
                    return chunks
    return chunks


def main() -> None:
    cfg = load_config()
    corpus = build_golden_30_paper_corpus()
    embedder = CharNgramHashEmbedder(dim=cfg.neo4j.embedding_dim)

    all_chunks: list[PaperChunk] = []
    papers_root = Path("data/papers")

    for spec in corpus:
        pdf_path = papers_root / spec.domain.value / f"{spec.paper_id}.pdf"
        if not pdf_path.exists():
            continue
        ent_ids = [e.canonical_id for e in spec.entities]
        for t in spec.triplets:
            if t.source_id not in ent_ids:
                ent_ids.append(t.source_id)
            if t.target_id not in ent_ids:
                ent_ids.append(t.target_id)
        extracted = _extract_chunks_from_pdf(
            pdf_path,
            paper_id=spec.paper_id,
            paper_title=spec.title,
            entity_ids=ent_ids,
            embedder=embedder,
        )
        all_chunks.extend(extracted)

    out_path = Path("data/experiments/pdf_chunks_index.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Persist without full 1024-dim vectors in JSON to keep local file fast & compact
    compact = [c.model_dump(exclude={"embedding"}) for c in all_chunks]
    out_path.write_text(json.dumps(compact, indent=2), encoding="utf-8")
    print(f"Indexed {len(all_chunks)} real PDF chunks across Golden corpus -> {out_path}")

    # Also upsert into live Neo4j if Docker Neo4j is currently running
    try:
        driver = GraphDatabase.driver(cfg.neo4j.uri, auth=(cfg.neo4j.user, cfg.neo4j.password))
        driver.verify_connectivity()
        with driver.session(database=cfg.neo4j.database) as session:
            Neo4jSchemaManager(cfg.neo4j).apply(session)
        with Neo4jUnitOfWork(driver, database=cfg.neo4j.database) as uow:
            for chunk in all_chunks:
                uow.repo.upsert_chunk(chunk)
            uow.commit()
        driver.close()
        print(f"Upserted {len(all_chunks)} (:Chunk) nodes into live Neo4j.")
    except Exception as exc:
        print(f"Neo4j not running locally (skipped live upsert, JSON index saved): {exc}")


if __name__ == "__main__":
    main()
