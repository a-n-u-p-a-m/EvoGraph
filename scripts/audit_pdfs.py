"""Audit and parse all downloaded arXiv PDFs in data/papers/ using PyMuPDF (fitz)."""

from __future__ import annotations

import json
from pathlib import Path

import fitz
import torch


def main() -> None:
    print(f"PyTorch {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    pdfs = sorted(Path("data/papers").rglob("*.pdf"))
    papers = []
    for p in pdfs:
        with fitz.open(p) as doc:
            pages = len(doc)
            chars = sum(len(pg.get_text()) for pg in doc)
        papers.append(
            {
                "file": str(p),
                "domain": p.parent.name,
                "pages": pages,
                "chars": chars,
            }
        )

    out_path = Path("data/experiments/pdf_corpus_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "pdf_count": len(papers),
        "total_pages": sum(x["pages"] for x in papers),
        "total_chars": sum(x["chars"] for x in papers),
        "papers": papers,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Audited {summary['pdf_count']} PDFs -> "
        f"{summary['total_pages']} pages, {summary['total_chars']:,} extracted chars."
    )


if __name__ == "__main__":
    main()
