"""PostgreSQL and In-Memory checkpoint persistence for cyclic LangGraph ingestion & HITL."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field


class CheckpointRecord(BaseModel):
    """Persisted snapshot of an ingestion thread for crash recovery and HITL pause/resume."""

    thread_id: str = Field(..., min_length=1)
    status: str
    state_json: str
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class CheckpointStore(ABC):
    """Abstract state store backing LangGraph pause/resume checkpoints."""

    @abstractmethod
    def ensure_schema(self) -> None: ...

    @abstractmethod
    def save(self, thread_id: str, status: str, state_json: str) -> CheckpointRecord: ...

    @abstractmethod
    def load(self, thread_id: str) -> CheckpointRecord | None: ...

    @abstractmethod
    def list_by_status(self, status: str) -> list[CheckpointRecord]: ...

    @abstractmethod
    def delete(self, thread_id: str) -> None: ...


class InMemoryCheckpointStore(CheckpointStore):
    """Fast deterministic checkpoint store for Layer 1 tests."""

    def __init__(self) -> None:
        self._records: dict[str, CheckpointRecord] = {}

    def ensure_schema(self) -> None:
        return None

    def save(self, thread_id: str, status: str, state_json: str) -> CheckpointRecord:
        rec = CheckpointRecord(
            thread_id=thread_id,
            status=status,
            state_json=state_json,
            updated_at=datetime.now(UTC),
        )
        self._records[thread_id] = rec
        return rec

    def load(self, thread_id: str) -> CheckpointRecord | None:
        rec = self._records.get(thread_id)
        return rec.model_copy(deep=True) if rec else None

    def list_by_status(self, status: str) -> list[CheckpointRecord]:
        return [rec.model_copy(deep=True) for rec in self._records.values() if rec.status == status]

    def delete(self, thread_id: str) -> None:
        self._records.pop(thread_id, None)


class PostgresCheckpointStore(CheckpointStore):
    """PostgreSQL checkpoint store backed by `psycopg` connection/DSN."""

    _CREATE_TABLE_SQL = """
    CREATE TABLE IF NOT EXISTS ingestion_checkpoints (
        thread_id TEXT PRIMARY KEY,
        status TEXT NOT NULL,
        state_json JSONB NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    CREATE INDEX IF NOT EXISTS idx_ingestion_checkpoints_status
        ON ingestion_checkpoints (status);
    """

    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    def _connect(self) -> Any:
        import psycopg

        return psycopg.connect(self._dsn)

    def ensure_schema(self) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(self._CREATE_TABLE_SQL)
            conn.commit()

    def save(self, thread_id: str, status: str, state_json: str) -> CheckpointRecord:
        now = datetime.now(UTC)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO ingestion_checkpoints (thread_id, status, state_json, updated_at)
                VALUES (%s, %s, %s::jsonb, %s)
                ON CONFLICT (thread_id)
                DO UPDATE SET status = EXCLUDED.status,
                              state_json = EXCLUDED.state_json,
                              updated_at = EXCLUDED.updated_at
                """,
                (thread_id, status, state_json, now),
            )
            conn.commit()
        return CheckpointRecord(
            thread_id=thread_id,
            status=status,
            state_json=state_json,
            updated_at=now,
        )

    def load(self, thread_id: str) -> CheckpointRecord | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT thread_id, status, state_json::text, updated_at
                FROM ingestion_checkpoints
                WHERE thread_id = %s
                """,
                (thread_id,),
            )
            row = cur.fetchone()
        if row is None:
            return None
        return CheckpointRecord(
            thread_id=row[0],
            status=row[1],
            state_json=row[2],
            updated_at=row[3],
        )

    def list_by_status(self, status: str) -> list[CheckpointRecord]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT thread_id, status, state_json::text, updated_at
                FROM ingestion_checkpoints
                WHERE status = %s
                ORDER BY updated_at DESC
                """,
                (status,),
            )
            rows = cur.fetchall()
        return [
            CheckpointRecord(
                thread_id=r[0],
                status=r[1],
                state_json=r[2],
                updated_at=r[3],
            )
            for r in rows
        ]

    def delete(self, thread_id: str) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "DELETE FROM ingestion_checkpoints WHERE thread_id = %s",
                (thread_id,),
            )
            conn.commit()
