"""
Tests for API Rate Limiting (SlowAPI integration).
Verifies rate limits on /query (10/min) and /ingest (3/min), 429 responses, pipeline bypass, and isolation.
Includes test isolation hardening (Pydantic v2 settings.model_copy preservation, isolated temporary upload storage, global pipeline restoration, and deterministic authentication assertions).
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch

from app.main import app
from app.api.routes import limiter
from app.config import get_settings
from app.pipeline.orchestrator import CiteGuardPipeline
from app.schemas import QueryResponse, CitedResponse, TokenUsage
from app.auth.db import init_auth_db
from app.auth.service import AuthService
from app.api.dependencies import set_pipeline_instance, reset_pipeline


@pytest.fixture(autouse=True)
def reset_limiter():
    """Reset rate limiter state before and after each test."""
    limiter.reset()
    yield
    limiter.reset()


@pytest.fixture(autouse=True)
def pipeline_isolation():
    """Ensure global pipeline state is saved and restored around every test."""
    try:
        yield
    finally:
        reset_pipeline()


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path):
    """Override application settings using Pydantic v2 model_copy to preserve all original settings while isolating storage paths."""
    original_settings = get_settings()
    custom_settings = original_settings.model_copy(update={
        "index_dir": str(tmp_path / "indexes"),
        "sample_docs_dir": str(tmp_path / "sample_docs"),
        "cache_dir": str(tmp_path / "cache"),
    })
    with patch("app.config.get_settings", return_value=custom_settings), \
         patch("app.api.routes.get_settings", return_value=custom_settings):
        yield custom_settings


@pytest.fixture
def auth_headers(tmp_path, monkeypatch):
    """Create authenticated test user headers."""
    test_auth_dir = tmp_path / "auth"
    test_auth_dir.mkdir(parents=True, exist_ok=True)
    real_db_path = test_auth_dir / "auth.db"
    monkeypatch.setattr("app.auth.db.get_auth_db_path", lambda: real_db_path)
    monkeypatch.setattr("app.auth.service.get_auth_db_path", lambda: real_db_path)
    monkeypatch.setattr("app.api.dependencies.get_auth_db_path", lambda: real_db_path)
    monkeypatch.setenv("JWT_SECRET_KEY", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
    init_auth_db()

    auth_service = AuthService()
    admin_id = auth_service.bootstrap_platform_admin("admin@citeguard.local", "SecureAdminPassword123!")
    tenant_id, _, token = auth_service.create_workspace("user@acme.com", "Acme", admin_id)
    auth_service.register_user(token, "UserPassword12345678!")
    jwt_token, _, _, _, _ = auth_service.authenticate_user("user@acme.com", "UserPassword12345678!")
    return {"Authorization": f"Bearer {jwt_token}"}


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


def _make_pdf_bytes(text: str = "Rate limit test PDF content.") -> bytes:
    import pymupdf
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 50), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_query_under_limit(client, auth_headers):
    """1. A request below the /query limit retains its existing behavior."""
    mock_pipeline = MagicMock(spec=CiteGuardPipeline)
    mock_pipeline.query.return_value = QueryResponse(
        response=CitedResponse(
            answer="ACME Cloud guarantees 99.95% uptime.",
            citations=[],
            is_supported=True,
            confidence_score=0.95
        ),
        cache_hit=False,
        latency_ms=100.0,
        retrieval_ms=50.0,
        generation_ms=50.0,
        tokens_used=TokenUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
        pipeline_mode="naive",
        retrieved_chunk_ids=[]
    )
    mock_retriever = MagicMock()
    mock_retriever.is_ready.return_value = True

    with patch("app.api.routes.get_tenant_retrieval_service", return_value=mock_retriever), \
         patch("app.api.routes.get_tenant_semantic_cache", return_value=MagicMock()), \
         patch("app.api.routes.CiteGuardPipeline", return_value=mock_pipeline):
        response = client.post("/query", json={"query": "What is the SLA uptime guarantee?"}, headers=auth_headers)
        assert response.status_code == 200
        data = response.json()
        assert data["response"]["answer"] == "ACME Cloud guarantees 99.95% uptime."


def test_query_exceeds_limit_returns_429(client, auth_headers):
    """2 & 3. Exceeding the /query limit returns HTTP 429 and does not invoke pipeline."""
    mock_pipeline = MagicMock(spec=CiteGuardPipeline)
    mock_pipeline.query.return_value = QueryResponse(
        response=CitedResponse(
            answer="Test answer",
            citations=[],
            is_supported=True,
            confidence_score=0.9
        ),
        cache_hit=False,
        latency_ms=100.0,
        retrieval_ms=50.0,
        generation_ms=50.0,
        tokens_used=TokenUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
        pipeline_mode="naive",
        retrieved_chunk_ids=[]
    )
    mock_retriever = MagicMock()
    mock_retriever.is_ready.return_value = True

    with patch("app.api.routes.get_tenant_retrieval_service", return_value=mock_retriever), \
         patch("app.api.routes.get_tenant_semantic_cache", return_value=MagicMock()), \
         patch("app.api.routes.CiteGuardPipeline", return_value=mock_pipeline):
        for _ in range(10):
            res = client.post("/query", json={"query": "What is the SLA?"}, headers=auth_headers)
            assert res.status_code == 200

        res_overflow = client.post("/query", json={"query": "What is the SLA?"}, headers=auth_headers)
        assert res_overflow.status_code == 429
        assert mock_pipeline.query.call_count == 10


def test_ingest_under_limit(client, auth_headers):
    """4. A request below the /ingest limit retains its existing behavior with robust response assertions."""
    with patch("app.api.routes.get_tenant_retrieval_service") as mock_get_retriever:
        mock_retriever = MagicMock()
        mock_retriever.corpus_hash = None
        mock_retriever.ingest_and_index.return_value = {
            "success": True,
            "total_chunks": 5
        }
        mock_get_retriever.return_value = mock_retriever

        response = client.post(
            "/ingest",
            headers=auth_headers,
            files={"files": ("test.pdf", _make_pdf_bytes(), "application/pdf")}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["total_chunks"] == 5
        assert data["corpus_updated"] is True


def test_ingest_exceeds_limit_returns_429(client, auth_headers):
    """5. Exceeding the /ingest limit returns HTTP 429."""
    with patch("app.api.routes.get_tenant_retrieval_service") as mock_get_retriever:
        mock_retriever = MagicMock()
        mock_retriever.corpus_hash = None
        mock_retriever.ingest_and_index.return_value = {
            "success": True,
            "total_chunks": 5
        }
        mock_get_retriever.return_value = mock_retriever

        for i in range(3):
            res = client.post(
                "/ingest",
                headers=auth_headers,
                files={"files": (f"test_{i}.pdf", _make_pdf_bytes(f"Test doc {i}"), "application/pdf")}
            )
            assert res.status_code == 200
            data = res.json()
            assert data["success"] is True
            assert data["total_chunks"] == 5

        res_overflow = client.post(
            "/ingest",
            headers=auth_headers,
            files={"files": ("test_overflow.pdf", _make_pdf_bytes("Overflow"), "application/pdf")}
        )
        assert res_overflow.status_code == 429


def test_ingest_admin_auth_retained(client):
    """6. Existing ingestion authentication still rejects missing or incorrect tokens with deterministic 401."""
    response_missing = client.post("/ingest")
    assert response_missing.status_code == 401

    response_wrong = client.post("/ingest", headers={"Authorization": "Bearer invalid_token"})
    assert response_wrong.status_code == 401


def test_rate_limit_isolation(client, auth_headers):
    """7. Rate-limit state does not leak between unrelated tests."""
    mock_pipeline = MagicMock(spec=CiteGuardPipeline)
    mock_pipeline.query.return_value = QueryResponse(
        response=CitedResponse(answer="Ans", citations=[], is_supported=True, confidence_score=0.9),
        cache_hit=False, latency_ms=10.0, retrieval_ms=5.0, generation_ms=5.0,
        tokens_used=TokenUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
        pipeline_mode="naive", retrieved_chunk_ids=[]
    )
    mock_retriever = MagicMock()
    mock_retriever.is_ready.return_value = True
    with patch("app.api.routes.get_tenant_retrieval_service", return_value=mock_retriever), \
         patch("app.api.routes.get_tenant_semantic_cache", return_value=MagicMock()), \
         patch("app.api.routes.CiteGuardPipeline", return_value=mock_pipeline):
        for _ in range(5):
            client.post("/query", json={"query": "Test query"}, headers=auth_headers)

        limiter.reset()

        mock_pipeline2 = MagicMock(spec=CiteGuardPipeline)
        mock_pipeline2.query.return_value = QueryResponse(
            response=CitedResponse(answer="Ans", citations=[], is_supported=True, confidence_score=0.9),
            cache_hit=False, latency_ms=10.0, retrieval_ms=5.0, generation_ms=5.0,
            tokens_used=TokenUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
            pipeline_mode="naive", retrieved_chunk_ids=[]
        )
        with patch("app.api.routes.CiteGuardPipeline", return_value=mock_pipeline2):
            res = client.post("/query", json={"query": "Test query"}, headers=auth_headers)
            assert res.status_code == 200


def test_app_initialization_and_routes(client):
    """8. Existing application initialization and route registration remain correct."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_429_response_is_safe(client, auth_headers):
    """9. The 429 response is safe and does not expose internal exceptions or secrets."""
    mock_pipeline = MagicMock(spec=CiteGuardPipeline)
    mock_pipeline.query.return_value = QueryResponse(
        response=CitedResponse(answer="Ans", citations=[], is_supported=True, confidence_score=0.9),
        cache_hit=False, latency_ms=10.0, retrieval_ms=5.0, generation_ms=5.0,
        tokens_used=TokenUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
        pipeline_mode="naive", retrieved_chunk_ids=[]
    )
    set_pipeline_instance(mock_pipeline)
    for _ in range(10):
        client.post("/query", json={"query": "Test query"}, headers=auth_headers)

    res = client.post("/query", json={"query": "Test query"}, headers=auth_headers)
    assert res.status_code == 429
    data = res.json()
    assert isinstance(data, dict)
    body_str = str(data)
    assert "GROQ" not in body_str
    assert "Traceback" not in body_str
    assert "api_key" not in body_str
