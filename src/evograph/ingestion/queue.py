"""Redis Streams job queue with consumer groups and dead-letter queue for Cold Path 1."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections import deque
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from evograph.graph.ontology import Domain


class IngestionJob(BaseModel):
    """Serializable paper ingestion job published to Redis Streams."""

    job_id: str = Field(..., min_length=1)
    paper_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    domain_hint: Domain | None = None
    source_path: str | None = None
    raw_text: str | None = None
    year: int | None = Field(default=None, ge=1900, le=2100)
    attempt: int = Field(default=0, ge=0)
    enqueued_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)


class StreamMessage(BaseModel):
    """Envelope pairing a stream message ID with its decoded IngestionJob."""

    message_id: str
    job: IngestionJob


class IngestionStreamQueue(ABC):
    """Abstract durable job queue decoupling paper submission from Cold Path 1 workers."""

    @abstractmethod
    async def ensure_group(self) -> None: ...

    @abstractmethod
    async def enqueue(self, job: IngestionJob) -> str: ...

    @abstractmethod
    async def read_batch(
        self,
        consumer_name: str,
        count: int = 10,
        block_ms: int = 1000,
    ) -> list[StreamMessage]: ...

    @abstractmethod
    async def ack(self, message_id: str) -> None: ...

    @abstractmethod
    async def send_to_dlq(self, message: StreamMessage, error: str) -> str: ...


class InMemoryStreamQueue(IngestionStreamQueue):
    """Deterministic in-memory Redis Streams twin for Layer 1 unit tests."""

    def __init__(self, stream_key: str = "evograph:ingestion:jobs") -> None:
        self.stream_key = stream_key
        self._seq = 0
        self._pending_queue: deque[StreamMessage] = deque()
        self.acked_ids: set[str] = set()
        self.dlq_entries: list[tuple[StreamMessage, str]] = []

    async def ensure_group(self) -> None:
        return None

    async def enqueue(self, job: IngestionJob) -> str:
        self._seq += 1
        msg_id = f"{self._seq}-0"
        self._pending_queue.append(StreamMessage(message_id=msg_id, job=job.model_copy(deep=True)))
        return msg_id

    async def read_batch(
        self,
        consumer_name: str,
        count: int = 10,
        block_ms: int = 1000,
    ) -> list[StreamMessage]:
        batch: list[StreamMessage] = []
        while self._pending_queue and len(batch) < count:
            batch.append(self._pending_queue.popleft())
        return batch

    async def ack(self, message_id: str) -> None:
        self.acked_ids.add(message_id)

    async def send_to_dlq(self, message: StreamMessage, error: str) -> str:
        self._seq += 1
        dlq_id = f"dlq-{self._seq}-0"
        self.dlq_entries.append((message, error))
        self.acked_ids.add(message.message_id)
        return dlq_id


class RedisStreamQueue(IngestionStreamQueue):
    """Production Redis Streams queue backed by `redis.asyncio` consumer groups."""

    def __init__(
        self,
        redis_client: Any,
        stream_key: str = "evograph:ingestion:jobs",
        consumer_group: str = "evograph-ingestion-workers",
        dlq_stream_key: str | None = None,
    ) -> None:
        self._redis = redis_client
        self.stream_key = stream_key
        self.consumer_group = consumer_group
        self.dlq_stream_key = dlq_stream_key or f"{stream_key}:dlq"

    async def ensure_group(self) -> None:
        try:
            await self._redis.xgroup_create(
                name=self.stream_key,
                groupname=self.consumer_group,
                id="0",
                mkstream=True,
            )
        except Exception as exc:
            # BUSYGROUP indicates the consumer group already exists (idempotent).
            if "BUSYGROUP" not in str(exc):
                raise

    async def enqueue(self, job: IngestionJob) -> str:
        msg_id = await self._redis.xadd(
            self.stream_key,
            {"payload": job.model_dump_json()},
        )
        return msg_id.decode("utf-8") if isinstance(msg_id, bytes) else str(msg_id)

    async def read_batch(
        self,
        consumer_name: str,
        count: int = 10,
        block_ms: int = 1000,
    ) -> list[StreamMessage]:
        raw = await self._redis.xreadgroup(
            groupname=self.consumer_group,
            consumername=consumer_name,
            streams={self.stream_key: ">"},
            count=count,
            block=block_ms,
        )
        messages: list[StreamMessage] = []
        for _stream, entries in raw or []:
            for entry_id, fields in entries:
                decoded_id = (
                    entry_id.decode("utf-8") if isinstance(entry_id, bytes) else str(entry_id)
                )
                payload_raw = fields.get(b"payload") or fields.get("payload")
                if isinstance(payload_raw, bytes):
                    payload_raw = payload_raw.decode("utf-8")
                job = IngestionJob.model_validate_json(str(payload_raw))
                messages.append(StreamMessage(message_id=decoded_id, job=job))
        return messages

    async def ack(self, message_id: str) -> None:
        await self._redis.xack(self.stream_key, self.consumer_group, message_id)

    async def send_to_dlq(self, message: StreamMessage, error: str) -> str:
        dlq_id = await self._redis.xadd(
            self.dlq_stream_key,
            {
                "original_id": message.message_id,
                "payload": message.job.model_dump_json(),
                "error": json.dumps({"message": error}),
            },
        )
        await self.ack(message.message_id)
        return dlq_id.decode("utf-8") if isinstance(dlq_id, bytes) else str(dlq_id)
