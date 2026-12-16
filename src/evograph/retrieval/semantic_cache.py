"""Semantic cache (Redis + In-Memory) reducing Hot Path query latency for near-duplicate queries."""

from __future__ import annotations

import hashlib
import json
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from evograph.ingestion.embeddings import cosine_similarity

_DIRECTIONAL_VERB_RE = re.compile(
    r"\b(extends?|refutes?|challenges?|adapts?|bridges?\s+to|derives?\s+from|"
    r"replaces?|improves?\s+(?:on|upon)|precedes?|causes?|cites?|beats?|"
    r"builds?\s+(?:on|upon)|transfers?\s+to|connects?\s+to)\b",
    re.IGNORECASE,
)
_FROM_TO_RE = re.compile(r"\bfrom\s+(.+?)\s+to\s+(.+)", re.IGNORECASE)
_CACHE_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "does",
        "did",
        "how",
        "why",
        "what",
        "which",
        "that",
        "this",
        "with",
        "into",
        "onto",
        "over",
        "under",
        "between",
        "across",
        "method",
        "paper",
        "claim",
        "model",
        "theory",
        "are",
        "was",
        "were",
        "can",
        "trace",
        "lineage",
        "explain",
    }
)
_CONTENT_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


def _extract_directional_sides(query: str) -> tuple[set[str], set[str]] | None:
    """Split a directional query into (subject_tokens, object_tokens) around its verb."""
    q = query.strip().lower()
    m_ft = _FROM_TO_RE.search(q)
    if m_ft:
        left = set(_CONTENT_TOKEN_RE.findall(m_ft.group(1))) - _CACHE_STOPWORDS
        right = set(_CONTENT_TOKEN_RE.findall(m_ft.group(2))) - _CACHE_STOPWORDS
        if left and right and left != right:
            return left, right
    m = _DIRECTIONAL_VERB_RE.search(q)
    if not m:
        return None
    left = set(_CONTENT_TOKEN_RE.findall(q[: m.start()])) - _CACHE_STOPWORDS
    right = set(_CONTENT_TOKEN_RE.findall(q[m.end() :])) - _CACHE_STOPWORDS
    if left and right and left != right:
        return left, right
    return None


def has_directional_order_conflict(query_a: str, query_b: str) -> bool:
    """Return True if two queries have swapped subject/object sides (e.g., X->Y vs Y->X)."""
    if not query_a or not query_b:
        return False
    sides_a = _extract_directional_sides(query_a)
    sides_b = _extract_directional_sides(query_b)
    if sides_a is None or sides_b is None:
        return False
    la, ra = sides_a
    lb, rb = sides_b
    same_order = len(la & lb) + len(ra & rb)
    swapped_order = len(la & rb) + len(ra & lb)
    return swapped_order > same_order


@dataclass
class _CacheEntry:
    query_text: str
    embedding: list[float]
    payload: dict[str, Any]
    expires_at: float
    scope_key: str = ""


class SemanticCache(ABC):
    """Abstract embedding-indexed semantic cache for Hot Path responses."""

    @abstractmethod
    async def get(
        self,
        query_embedding: list[float],
        *,
        scope_key: str = "",
        query_text: str = "",
    ) -> dict[str, Any] | None: ...

    @abstractmethod
    async def set(
        self,
        query_text: str,
        query_embedding: list[float],
        payload: dict[str, Any],
        *,
        scope_key: str = "",
    ) -> None: ...

    @abstractmethod
    def stats(self) -> dict[str, int | float]: ...


class InMemorySemanticCache(SemanticCache):
    """Deterministic in-memory semantic cache with cosine threshold and TTL expiration."""

    def __init__(
        self,
        *,
        similarity_threshold: float = 0.94,
        ttl_seconds: int = 3600,
        max_entries: int = 500,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._threshold = similarity_threshold
        self._ttl_seconds = ttl_seconds
        self._max_entries = max_entries
        self._clock = clock
        self._entries: list[_CacheEntry] = []
        self._hits = 0
        self._misses = 0

    def _evict_expired(self) -> None:
        now = self._clock()
        self._entries = [e for e in self._entries if e.expires_at > now]

    async def get(
        self,
        query_embedding: list[float],
        *,
        scope_key: str = "",
        query_text: str = "",
    ) -> dict[str, Any] | None:
        self._evict_expired()
        best_payload: dict[str, Any] | None = None
        best_sim = -1.0
        for entry in self._entries:
            if entry.scope_key != scope_key:
                continue
            if query_text and has_directional_order_conflict(query_text, entry.query_text):
                continue
            sim = cosine_similarity(query_embedding, entry.embedding)
            if sim >= self._threshold and sim > best_sim:
                best_sim = sim
                best_payload = entry.payload
        if best_payload is not None:
            self._hits += 1
            return dict(best_payload)
        self._misses += 1
        return None

    async def set(
        self,
        query_text: str,
        query_embedding: list[float],
        payload: dict[str, Any],
        *,
        scope_key: str = "",
    ) -> None:
        self._evict_expired()
        if len(self._entries) >= self._max_entries:
            self._entries.pop(0)
        self._entries.append(
            _CacheEntry(
                query_text=query_text,
                embedding=list(query_embedding),
                payload=dict(payload),
                expires_at=self._clock() + self._ttl_seconds,
                scope_key=scope_key,
            )
        )

    def stats(self) -> dict[str, int | float]:
        total = self._hits + self._misses
        hit_rate = (self._hits / total) if total > 0 else 0.0
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(hit_rate, 4),
            "entries": len(self._entries),
        }


class RedisSemanticCache(SemanticCache):
    """Redis-backed semantic cache storing recent query embeddings and responses with TTL."""

    def __init__(
        self,
        redis_client: Any,
        *,
        similarity_threshold: float = 0.94,
        ttl_seconds: int = 3600,
        key_prefix: str = "evograph:semcache",
    ) -> None:
        self._redis = redis_client
        self._threshold = similarity_threshold
        self._ttl_seconds = ttl_seconds
        self._index_key = f"{key_prefix}:keys"
        self._prefix = key_prefix
        self._hits = 0
        self._misses = 0

    async def get(
        self,
        query_embedding: list[float],
        *,
        scope_key: str = "",
        query_text: str = "",
    ) -> dict[str, Any] | None:
        keys = await self._redis.lrange(self._index_key, 0, 199)
        best_payload: dict[str, Any] | None = None
        best_sim = -1.0
        for raw_key in keys or []:
            key = raw_key.decode("utf-8") if isinstance(raw_key, bytes) else str(raw_key)
            raw_val = await self._redis.get(key)
            if not raw_val:
                continue
            record = json.loads(raw_val.decode("utf-8") if isinstance(raw_val, bytes) else raw_val)
            if str(record.get("scope_key", "")) != scope_key:
                continue
            if query_text and has_directional_order_conflict(
                query_text, str(record.get("query_text", ""))
            ):
                continue
            sim = cosine_similarity(query_embedding, record["embedding"])
            if sim >= self._threshold and sim > best_sim:
                best_sim = sim
                best_payload = record["payload"]

        if best_payload is not None:
            self._hits += 1
            return dict(best_payload)
        self._misses += 1
        return None

    async def set(
        self,
        query_text: str,
        query_embedding: list[float],
        payload: dict[str, Any],
        *,
        scope_key: str = "",
    ) -> None:
        digest = hashlib.sha256(f"{scope_key}::{query_text}".encode()).hexdigest()[:24]
        entry_key = f"{self._prefix}:{digest}"
        blob = json.dumps(
            {
                "query_text": query_text,
                "scope_key": scope_key,
                "embedding": query_embedding,
                "payload": payload,
            }
        )
        await self._redis.setex(entry_key, self._ttl_seconds, blob)
        await self._redis.lpush(self._index_key, entry_key)
        await self._redis.ltrim(self._index_key, 0, 199)

    def stats(self) -> dict[str, int | float]:
        total = self._hits + self._misses
        hit_rate = (self._hits / total) if total > 0 else 0.0
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(hit_rate, 4),
        }
