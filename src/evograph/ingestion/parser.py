"""Document parsing abstractions for Docling, MinerU, and structured scientific text."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from pathlib import Path

from pydantic import BaseModel, Field

from evograph.ingestion.queue import IngestionJob


class ParsedSection(BaseModel):
    heading: str
    content: str


class ParsedPaper(BaseModel):
    """Structured scientific document output fed into triplet extraction."""

    paper_id: str
    title: str
    year: int | None = None
    abstract: str = ""
    sections: list[ParsedSection] = Field(default_factory=list)
    full_markdown: str = ""


class DocumentParser(ABC):
    """Strategy interface for PDF / Markdown scientific paper parsing."""

    @abstractmethod
    def parse(self, job: IngestionJob) -> ParsedPaper: ...


class StructuredTextParser(DocumentParser):
    """Deterministic Markdown/text section parser used for offline tests and text corpora."""

    _HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)

    def parse(self, job: IngestionJob) -> ParsedPaper:
        text = job.raw_text
        if not text and job.source_path:
            path = Path(job.source_path)
            if not path.exists():
                raise FileNotFoundError(f"Paper source file not found: {path}")
            text = path.read_text(encoding="utf-8")
        if not text:
            raise ValueError(f"IngestionJob {job.job_id!r} provides neither raw_text nor source.")

        matches = list(self._HEADING_RE.finditer(text))
        sections: list[ParsedSection] = []
        abstract = ""

        if not matches:
            sections.append(ParsedSection(heading="Body", content=text.strip()))
            abstract = text.strip()[:400]
        else:
            for idx, match in enumerate(matches):
                heading = match.group(2).strip()
                start = match.end()
                end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
                body = text[start:end].strip()
                if body:
                    sections.append(ParsedSection(heading=heading, content=body))
                    if heading.lower() == "abstract":
                        abstract = body

        return ParsedPaper(
            paper_id=job.paper_id,
            title=job.title,
            year=job.year,
            abstract=abstract,
            sections=sections,
            full_markdown=text.strip(),
        )


class DoclingDocumentParser(DocumentParser):
    """Production PDF parser using IBM Docling when installed, delegating markdown structuring."""

    def __init__(self) -> None:
        self._md_parser = StructuredTextParser()

    def parse(self, job: IngestionJob) -> ParsedPaper:
        if job.raw_text and not job.source_path:
            return self._md_parser.parse(job)
        if not job.source_path:
            raise ValueError("DoclingDocumentParser requires job.source_path for PDF conversion.")

        try:
            from docling.document_converter import DocumentConverter
        except ImportError as exc:
            raise RuntimeError(
                "Docling is not installed. Install with `pip install 'evograph[ingestion]'`."
            ) from exc

        converter = DocumentConverter()
        result = converter.convert(job.source_path)
        markdown = result.document.export_to_markdown()
        enriched_job = job.model_copy(update={"raw_text": markdown, "source_path": None})
        return self._md_parser.parse(enriched_job)


class MinerUDocumentParser(DocumentParser):
    """Adapter for MinerU pre-converted Markdown artifacts or raw text."""

    def __init__(self) -> None:
        self._md_parser = StructuredTextParser()

    def parse(self, job: IngestionJob) -> ParsedPaper:
        return self._md_parser.parse(job)
