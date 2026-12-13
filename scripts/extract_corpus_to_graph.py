"""Extract entities, typed lineages, PDF chunks, and quantitative claims from all downloaded PDFs.

Uses Cold Path 1's cyclic `IngestionAgent` when local Ollama (`qwen3:4b`) or vLLM is detected,
or falls back cleanly to layout-aware offline heuristic extraction (`--offline-heuristic`).
Commits into live Neo4j if available and exports `data/experiments/extracted_corpus_graph.json`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from evograph.api.main import AppContainer, drain_ingestion_queue_once
from evograph.config import load_config
from evograph.graph.ontology import Domain
from evograph.ingestion.pdf_cleaner import clean_pdf_page_text, detect_section_heading
from evograph.ingestion.queue import IngestionJob
from evograph.serving.local_llm import auto_detect_cascade_client


def _extract_pdf_text(pdf_path: Path, max_pages: int = 10) -> tuple[str, int]:
    import fitz

    with fitz.open(pdf_path) as doc:
        page_count = len(doc)
        pages = [clean_pdf_page_text(doc[i].get_text()) for i in range(min(max_pages, page_count))]
    return "\n\n".join(p for p in pages if p), page_count


def _discover_pdfs(papers_dir: Path) -> list[tuple[Domain, Path]]:
    domain_map = {
        "mechanistic_interpretability": Domain.MECHANISTIC_INTERPRETABILITY,
        "graph_ml": Domain.GRAPH_ML,
        "causal_ai": Domain.CAUSAL_AI,
    }
    found: list[tuple[Domain, Path]] = []
    for folder, dom in domain_map.items():
        subdir = papers_dir / folder
        if not subdir.exists():
            continue
        for pdf in sorted(subdir.glob("*.pdf")):
            found.append((dom, pdf))
    return found


async def run_extraction(
    *,
    papers_dir: Path,
    limit: int | None = None,
    use_live_stores: bool = False,
    offline_heuristic: bool = False,
) -> dict[str, Any]:
    cfg = load_config()
    cascade = None if offline_heuristic else auto_detect_cascade_client(cfg.serving)
    container = (
        AppContainer.build_live(config=cfg, cascade_client=cascade)
        if use_live_stores
        else AppContainer.build_local_seeded(config=cfg, cascade_client=cascade)
    )

    pdfs = _discover_pdfs(papers_dir)
    if limit is not None:
        pdfs = pdfs[:limit]

    queued = 0
    for idx, (domain, pdf_path) in enumerate(pdfs, start=1):
        text, pages = _extract_pdf_text(pdf_path)
        heading = detect_section_heading(text, default="Abstract")
        paper_id = pdf_path.stem.lower().replace(" ", "_")
        title = pdf_path.stem.replace("_", " ").title()
        job = IngestionJob(
            job_id=f"corpus-{idx:03d}-{paper_id[:20]}",
            paper_id=paper_id,
            title=title,
            domain_hint=domain,
            raw_text=f"# {heading}\n{text[:12000]}",
            metadata={"source_pdf": str(pdf_path), "page_count": pages},
        )
        await container.stream_queue.enqueue(job)
        queued += 1

    processed_total = 0
    claims_total = 0
    committed_nodes: list[str] = []
    while True:
        batch = await drain_ingestion_queue_once(container)
        if batch["processed_jobs"] == 0:
            break
        processed_total += int(batch["processed_jobs"])
        claims_total += int(batch["extracted_claims"])
        committed_nodes.extend(batch["committed_nodes"])

    status = container.runtime_status()
    summary = {
        "papers_dir": str(papers_dir),
        "pdfs_discovered": len(pdfs),
        "jobs_queued": queued,
        "jobs_processed": processed_total,
        "newly_committed_nodes": committed_nodes,
        "extracted_claims": claims_total,
        "llm_mode": container.query_service.synthesizer_mode,
        "final_graph_status": status,
    }
    out_path = Path("data/experiments/extracted_corpus_graph.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract downloaded arXiv PDFs into EvoGraph.")
    parser.add_argument("--papers-dir", type=Path, default=Path("data/papers"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--live", action="store_true", help="Commit directly to live Docker Neo4j")
    parser.add_argument(
        "--offline-heuristic",
        action="store_true",
        help="Skip Ollama/vLLM probing and use deterministic offline extraction",
    )
    args = parser.parse_args()
    result = asyncio.run(
        run_extraction(
            papers_dir=args.papers_dir,
            limit=args.limit,
            use_live_stores=args.live,
            offline_heuristic=args.offline_heuristic,
        )
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
