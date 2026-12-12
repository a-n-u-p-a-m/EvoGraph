"""Async scholarly metadata enrichment via OpenAlex & Semantic Scholar with local caching."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from pydantic import BaseModel, Field


class EnrichedPaperMetadata(BaseModel):
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str = ""
    citation_count: int = 0
    doi: str | None = None
    source: str = "cache"


class PaperMetadataEnricher:
    """Queries OpenAlex (open, no API key required) with graceful local JSON caching."""

    def __init__(self, cache_path: str | Path = "data/experiments/metadata_cache.json") -> None:
        self._cache_path = Path(cache_path)
        self._cache: dict[str, dict[str, object]] = {}
        if self._cache_path.exists():
            try:
                self._cache = json.loads(self._cache_path.read_text(encoding="utf-8"))
            except Exception:
                self._cache = {}

    def _save_cache(self) -> None:
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache_path.write_text(json.dumps(self._cache, indent=2), encoding="utf-8")

    async def enrich_by_title(self, title: str) -> EnrichedPaperMetadata | None:
        key = title.strip().lower()
        if key in self._cache:
            return EnrichedPaperMetadata.model_validate(self._cache[key])

        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(
                    "https://api.openalex.org/works",
                    params={"search": title, "per-page": 1},
                )
                resp.raise_for_status()
                results = resp.json().get("results", [])
                if not results:
                    return None
                work = results[0]
                authors = [
                    str(a.get("author", {}).get("display_name", ""))
                    for a in work.get("authorships", [])
                    if a.get("author", {}).get("display_name")
                ]
                venue = str(
                    (work.get("primary_location") or {}).get("source", {}).get("display_name", "")
                    if isinstance((work.get("primary_location") or {}).get("source"), dict)
                    else ""
                )
                meta = EnrichedPaperMetadata(
                    title=str(work.get("title") or title),
                    authors=authors[:12],
                    year=work.get("publication_year"),
                    venue=venue,
                    citation_count=int(work.get("cited_by_count") or 0),
                    doi=work.get("doi"),
                    source="openalex",
                )
                self._cache[key] = meta.model_dump()
                self._save_cache()
                return meta
        except Exception:
            return None
