"""Unit of Work pattern providing atomic graph commits with guaranteed rollback."""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import TracebackType
from typing import Any

from evograph.graph.repository import (
    GraphRepository,
    InMemoryGraphRepository,
    InMemoryGraphStore,
    Neo4jGraphRepository,
)


class AbstractUnitOfWork(ABC):
    """Transactional boundary wrapping a GraphRepository with commit/rollback guarantees."""

    repo: GraphRepository

    def __enter__(self) -> AbstractUnitOfWork:
        self._committed = False
        self._begin()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        try:
            if exc_type is not None or not self._committed:
                self.rollback()
        finally:
            self._close()

    @abstractmethod
    def _begin(self) -> None: ...

    @abstractmethod
    def _commit(self) -> None: ...

    @abstractmethod
    def rollback(self) -> None: ...

    def _close(self) -> None:
        return None

    def commit(self) -> None:
        self._commit()
        self._committed = True


class InMemoryUnitOfWork(AbstractUnitOfWork):
    """Copy-on-write transactional Unit of Work over InMemoryGraphStore."""

    def __init__(
        self,
        store: InMemoryGraphStore,
        fail_on_commit: bool = False,
    ) -> None:
        self._store = store
        self._fail_on_commit = fail_on_commit
        self._staged_repo: InMemoryGraphRepository | None = None

    def _begin(self) -> None:
        self._staged_repo = InMemoryGraphRepository(
            nodes=self._store.nodes,
            edges=self._store.edges,
            chunks=self._store.chunks,
            claims=self._store.claims,
        )
        self.repo = self._staged_repo

    def _commit(self) -> None:
        if self._fail_on_commit:
            raise RuntimeError("Injected commit failure for rollback testing.")
        if self._staged_repo is None:
            raise RuntimeError("UnitOfWork has not been entered.")
        nodes, edges, chunks, claims = self._staged_repo.snapshot()
        self._store.nodes = nodes
        self._store.edges = edges
        self._store.chunks = chunks
        self._store.claims = claims

    def rollback(self) -> None:
        # Discard staged mutations and re-sync view to last committed store state.
        self._staged_repo = InMemoryGraphRepository(
            nodes=self._store.nodes,
            edges=self._store.edges,
            chunks=self._store.chunks,
            claims=self._store.claims,
        )
        self.repo = self._staged_repo


class Neo4jUnitOfWork(AbstractUnitOfWork):
    """Explicit Neo4j transaction Unit of Work ensuring all-or-nothing graph commits."""

    def __init__(self, driver: Any, database: str = "neo4j") -> None:
        self._driver = driver
        self._database = database
        self._session: Any = None
        self._tx: Any = None

    def _begin(self) -> None:
        self._session = self._driver.session(database=self._database)
        self._tx = self._session.begin_transaction()
        self.repo = Neo4jGraphRepository(self._tx)

    def _commit(self) -> None:
        if self._tx is None:
            raise RuntimeError("Neo4j transaction is not active.")
        self._tx.commit()

    def rollback(self) -> None:
        if self._tx is not None and not self._tx.closed():
            self._tx.rollback()

    def _close(self) -> None:
        if self._tx is not None and not self._tx.closed():
            self._tx.close()
        if self._session is not None:
            self._session.close()
        self._tx = None
        self._session = None
