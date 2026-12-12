"""Semantic cache (Redis + In-Memory) reducing Hot Path query latency for near-duplicate queries."""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from evograph.ingestion.embeddings import cosine_similarity


@dataclass
class _CacheEntry:
    query_text: str
    embedding: list[float]
    payload: dict[str, Any]
    expires_at: float


class SemanticCache(ABC):
    """Abstract embedding-indexed semantic cache for Hot Path responses."""

    @abstractmethod
    async def get(self, query_embedding: list[float]) -> dict[str, Any] | None: ...

    @abstractmethod
    async def set(
        self,
        query_text: str,
        query_embedding: list[float],
        payload: dict[str, Any],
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

    async def get(self, query_embedding: list[float]) -> dict[str, Any] | None:
        self._evict_expired()
        best_payload: dict[str, Any] | None = None
        best_sim = -1.0
        for entry in self._entries:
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

    async def get(self, query_embedding: list[float]) -> dict[str, Any] | None:
        keys = await self._redis.lrange(self._index_key, 0, 199)
        best_payload: dict[str, Any] | None = None
        best_sim = -1.0
        for raw_key in keys or []:
            key = raw_key.decode("utf-8") if isinstance(raw_key, bytes) else str(raw_key)
            raw_val = await self._redis.get(key)
            if not raw_val:
                continue
            record = json.loads(raw_val.decode("utf-8") if isinstance(raw_val, bytes) else raw_val)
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
    ) -> None:
        entry_key = f"{self._prefix}:{abs(hash(query_text))}"
        blob = json.dumps(
            {
                "query_text": query_text,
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
