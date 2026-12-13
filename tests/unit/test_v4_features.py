"""Unit and contract tests for EvoGraph v4 features:
- Multi-turn conversational Q&A & coreference query rewriting
- Tarjan What-If Articulation Removal simulation
- Optional EVOGRAPH_API_KEY write-route auth, sliding-window rate limiting, & 25 MB upload cap
- Live POST /api/v1/eval/benchmark60 endpoint
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from evograph.api.main import AppContainer, create_app
from evograph.api.security import MAX_PDF_UPLOAD_BYTES, SlidingWindowRateLimiter
from evograph.api.service import ConversationTurn, QueryRequest, rewrite_followup_query
from evograph.retrieval.communities import simulate_articulation_removal


@pytest.mark.unit
@pytest.mark.asyncio
async def test_multiturn_coreference_query_rewriting_and_execution() -> None:
    history = [
        ConversationTurn(
            role="user",
            content="Why do Causal GNNs (CAL) refute GNN Explainer?",
            entity_names=["Causal GNNs (CAL)", "GNN Explainer", "Do-Calculus & Backdoor Adj."],
        ),
        ConversationTurn(
            role="assistant",
            content="Causal GNNs (CAL) refute GNN Explainer via backdoor adjustment.",
            entity_names=["Causal GNNs (CAL)", "GNN Explainer"],
        ),
    ]
    rewritten, changed = rewrite_followup_query("And how did DIR-GNN improve on that?", history)
    assert changed is True
    assert "Causal GNNs (CAL)" in rewritten

    # Standalone detailed query without coreference is left untouched
    standalone, changed2 = rewrite_followup_query(
        "Trace the methodological lineage from Circuits to Automated Circuit Discovery",
        history,
    )
    assert changed2 is False
    assert standalone.startswith("Trace the methodological")

    container = AppContainer.build_local_seeded()
    resp = await container.query_service.execute(
        QueryRequest(
            query="How did DIR-GNN build on that?",
            history=history,
            strategy="bridge_aware",
            k_hop=2,
        )
    )
    assert not resp.blocked
    assert resp.rewritten_from_history is True
    assert "Causal GNNs (CAL)" in resp.effective_query
    assert resp.grounding is not None and resp.grounding.is_grounded


@pytest.mark.unit
def test_tarjan_what_if_articulation_removal_fractures_graph() -> None:
    container = AppContainer.build_local_seeded()
    with container.uow_factory() as uow:
        nodes = uow.repo.list_nodes()
        edges = uow.repo.list_edges()

    artic_node = next(n for n in nodes if n.is_articulation)
    impact = simulate_articulation_removal(artic_node.id, nodes, edges)
    assert impact.found is True
    assert impact.is_critical_articulation is True
    assert impact.components_after > impact.components_before
    assert len(impact.severed_edge_ids) >= 2
    assert artic_node.name in impact.impact_summary

    app = create_app(container=container)
    client = TestClient(app)
    resp = client.get(f"/api/v1/graph/articulation-impact?node_id={artic_node.id}")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["is_critical_articulation"] is True
    assert payload["components_after"] > payload["components_before"]


@pytest.mark.unit
def test_api_key_auth_rate_limiting_and_pdf_size_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. SlidingWindowRateLimiter unit check
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60.0)
    ok1, rem1, _ = limiter.check("127.0.0.1", now=100.0)
    ok2, rem2, _ = limiter.check("127.0.0.1", now=101.0)
    ok3, rem3, _ = limiter.check("127.0.0.1", now=102.0)
    assert (ok1, rem1) == (True, 1)
    assert (ok2, rem2) == (True, 0)
    assert (ok3, rem3) == (False, 0)
    # Window slides past 100.0 + 60.0
    ok4, _, _ = limiter.check("127.0.0.1", now=161.0)
    assert ok4 is True

    # 2. Enforce EVOGRAPH_API_KEY on write endpoints while keeping GET /health open
    monkeypatch.setenv("EVOGRAPH_API_KEY", "test-secret-key-123")
    monkeypatch.setenv("EVOGRAPH_RATE_LIMIT_PER_MIN", "6")
    app = create_app(container=AppContainer.build_local_seeded())
    client = TestClient(app)

    assert client.get("/health").status_code == 200

    # Write endpoint without API key -> 401
    unauth = client.post("/api/v1/ingest/process-now")
    assert unauth.status_code == 401
    assert "X-RateLimit-Limit" in unauth.headers

    # Valid X-API-Key -> 200
    auth_x = client.post("/api/v1/ingest/process-now", headers={"X-API-Key": "test-secret-key-123"})
    assert auth_x.status_code == 200

    # Valid Bearer token -> 200
    auth_bearer = client.post(
        "/api/v1/ingest/process-now",
        headers={"Authorization": "Bearer test-secret-key-123"},
    )
    assert auth_bearer.status_code == 200

    # Oversized PDF -> 413 Payload Too Large (avoid allocating >25 MiB twice by monkeypatching cap)
    monkeypatch.setattr("evograph.api.main.MAX_PDF_UPLOAD_BYTES", 64)
    big_pdf = b"%PDF-1.4\n" + (b"A" * 128)
    too_big = client.post(
        "/api/v1/ingest/pdf",
        headers={"X-API-Key": "test-secret-key-123"},
        files={"file": ("huge.pdf", big_pdf, "application/pdf")},
    )
    assert too_big.status_code == 413
    assert MAX_PDF_UPLOAD_BYTES == 25 * 1024 * 1024

    # Exceeding per-minute rate limit -> 429
    statuses = [client.get("/api/v1/status").status_code for _ in range(5)]
    assert 429 in statuses


@pytest.mark.unit
def test_live_benchmark60_endpoint() -> None:
    app = create_app(container=AppContainer.build_local_seeded())
    client = TestClient(app)
    resp = client.post("/api/v1/eval/benchmark60")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_questions"] == 60
    assert data["raw_enum_leakage_count"] == 0
    assert data["answerable_grounding_rate"] >= 0.90
    assert data["abstention_accuracy"] >= 0.90
    assert len(data["by_category"]) >= 5
