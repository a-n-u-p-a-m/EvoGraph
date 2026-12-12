"""Chunk all downloaded arXiv PDFs into clean, section-aware PaperChunks & QuantitativeClaims.

Applies layout-aware cleaning (de-hyphenation, stripping author emails, arXiv watermarks,
and figure-axis dumps), writes `data/experiments/pdf_chunks_index.json`, and upserts
`(:Chunk)` and `(:Claim)` nodes into live Neo4j when running.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import fitz
from neo4j import GraphDatabase

from evograph.config import load_config
from evograph.graph import Neo4jSchemaManager, Neo4jUnitOfWork, PaperChunk, QuantitativeClaim
from evograph.ingestion import CharNgramHashEmbedder, build_golden_30_paper_corpus
from evograph.ingestion.pdf_cleaner import (
    clean_pdf_page_text,
    detect_section_heading,
    extract_quantitative_claims_from_text,
)

_WS_RE = re.compile(r"\s+")


def _extract_chunks_and_claims_from_pdf(
    pdf_path: Path,
    *,
    paper_id: str,
    paper_title: str,
    entity_ids: list[str],
    embedder: CharNgramHashEmbedder,
    max_chunks_per_paper: int = 8,
) -> tuple[list[PaperChunk], list[QuantitativeClaim]]:
    chunks: list[PaperChunk] = []
    claims: list[QuantitativeClaim] = []
    current_section = "Abstract"
    full_cleaned_pages: list[str] = []

    with fitz.open(pdf_path) as doc:
        for page_idx in range(min(10, len(doc))):
            raw_text = doc[page_idx].get_text()
            if "References" in raw_text and page_idx >= 5:
                raw_text = raw_text.split("References", 1)[0]

            cleaned_page = clean_pdf_page_text(raw_text)
            full_cleaned_pages.append(cleaned_page)
            current_section = detect_section_heading(cleaned_page, default=current_section)

            paragraphs = [p.strip() for p in cleaned_page.split("\n\n") if p.strip()]
            if len(paragraphs) <= 1:
                # Split single-newline blocks into ~550-char narrative windows
                joined = _WS_RE.sub(" ", cleaned_page).strip()
                paragraphs = [joined[i : i + 620] for i in range(0, len(joined), 560)]

            for para in paragraphs:
                current_section = detect_section_heading(para, default=current_section)
                cleaned = _WS_RE.sub(" ", para).strip()
                if len(cleaned) < 200 or cleaned.lower().startswith(("figure ", "table ")):
                    continue
                excerpt = cleaned[:680]
                if len(cleaned) > 680:
                    excerpt = excerpt.rsplit(" ", 1)[0] + "..."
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
                    break
            if len(chunks) >= max_chunks_per_paper:
                break

    if entity_ids:
        claims = extract_quantitative_claims_from_text(
            "\n\n".join(full_cleaned_pages),
            paper_id=paper_id,
            entity_id=entity_ids[0],
            max_claims=3,
        )
    return chunks, claims


def main() -> None:
    cfg = load_config()
    corpus = build_golden_30_paper_corpus()
    embedder = CharNgramHashEmbedder(dim=cfg.neo4j.embedding_dim)

    all_chunks: list[PaperChunk] = []
    all_claims: list[QuantitativeClaim] = []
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
        extracted_chunks, extracted_claims = _extract_chunks_and_claims_from_pdf(
            pdf_path,
            paper_id=spec.paper_id,
            paper_title=spec.title,
            entity_ids=ent_ids,
            embedder=embedder,
        )
        all_chunks.extend(extracted_chunks)
        all_claims.extend(extracted_claims)

    out_path = Path("data/experiments/pdf_chunks_index.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    compact = [c.model_dump(exclude={"embedding"}) for c in all_chunks]
    out_path.write_text(json.dumps(compact, indent=2), encoding="utf-8")

    claims_path = Path("data/experiments/pdf_claims_index.json")
    claims_path.write_text(
        json.dumps([c.model_dump(mode="json") for c in all_claims], indent=2),
        encoding="utf-8",
    )
    print(
        f"Indexed {len(all_chunks)} clean PDF chunks + {len(all_claims)} quantitative claims "
        f"-> {out_path}"
    )

    try:
        driver = GraphDatabase.driver(cfg.neo4j.uri, auth=(cfg.neo4j.user, cfg.neo4j.password))
        driver.verify_connectivity()
        with driver.session(database=cfg.neo4j.database) as session:
            Neo4jSchemaManager(cfg.neo4j).apply(session)
        with Neo4jUnitOfWork(driver, database=cfg.neo4j.database) as uow:
            for chunk in all_chunks:
                uow.repo.upsert_chunk(chunk)
            for claim in all_claims:
                uow.repo.upsert_claim(claim)
            uow.commit()
        driver.close()
        print(f"Upserted {len(all_chunks)} chunks & {len(all_claims)} claims into live Neo4j.")
    except Exception as exc:
        print(f"Neo4j not running locally (skipped live upsert, JSON indexes saved): {exc}")


if __name__ == "__main__":
    main()
