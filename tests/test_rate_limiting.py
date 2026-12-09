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


@pytest.fixture(autouse=True)
def reset_limiter():
    """Reset rate limiter state before and after each test."""
    limiter.reset()
    yield
    limiter.reset()


@pytest.fixture(autouse=True)
def pipeline_isolation():
    """Ensure global pipeline state is saved and restored around every test."""
    import app.api.dependencies as deps
    original_pipeline = deps._pipeline
    try:
        yield
    finally:
        deps._pipeline = original_pipeline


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
def client():
    """Create test client."""
    return TestClient(app)


def test_query_under_limit(client):
    """1. A request below the /query limit retains its existing behavior."""
    with patch("app.api.routes.get_pipeline") as mock_get_pipeline:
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
        mock_get_pipeline.return_value = mock_pipeline

        response = client.post("/query", json={"query": "What is the SLA uptime guarantee?"})
        assert response.status_code == 200
        data = response.json()
        assert data["response"]["answer"] == "ACME Cloud guarantees 99.95% uptime."


def test_query_exceeds_limit_returns_429(client):
    """2 & 3. Exceeding the /query limit returns HTTP 429 and does not invoke pipeline."""
    with patch("app.api.routes.get_pipeline") as mock_get_pipeline:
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
        mock_get_pipeline.return_value = mock_pipeline

        # /query limit is 10/minute. Make 10 requests successfully.
        for _ in range(10):
            res = client.post("/query", json={"query": "What is the SLA?"})
            assert res.status_code == 200

        # 11th request exceeds limit -> should return 429
        res_overflow = client.post("/query", json={"query": "What is the SLA?"})
        assert res_overflow.status_code == 429

        # Pipeline query should be called exactly 10 times, not 11
        assert mock_pipeline.query.call_count == 10


def test_ingest_under_limit(client):
    """4. A request below the /ingest limit retains its existing behavior with robust response assertions."""
    settings = get_settings()
    with patch("app.pipeline.orchestrator.CiteGuardPipeline") as mock_pipeline_cls:
        mock_pipeline = MagicMock()
        mock_pipeline.retrieval_service.ingest_and_index.return_value = {
            "success": True,
            "total_chunks": 5
        }
        mock_pipeline_cls.return_value = mock_pipeline

        response = client.post(
            "/ingest",
            headers={"X-Admin-Key": settings.admin_api_key},
            files={"files": ("test.pdf", b"%PDF-1.4 test pdf content", "application/pdf")}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["total_chunks"] == 5
        assert data["corpus_updated"] is True


def test_ingest_exceeds_limit_returns_429(client):
    """5. Exceeding the /ingest limit returns HTTP 429."""
    settings = get_settings()
    with patch("app.pipeline.orchestrator.CiteGuardPipeline") as mock_pipeline_cls:
        mock_pipeline = MagicMock()
        mock_pipeline.retrieval_service.ingest_and_index.return_value = {
            "success": True,
            "total_chunks": 5
        }
        mock_pipeline_cls.return_value = mock_pipeline

        # /ingest limit is 3/minute. Make 3 successful requests.
        for _ in range(3):
            res = client.post(
                "/ingest",
                headers={"X-Admin-Key": settings.admin_api_key},
                files={"files": ("test.pdf", b"%PDF-1.4 test pdf content", "application/pdf")}
            )
            assert res.status_code == 200
            data = res.json()
            assert data["success"] is True
            assert data["total_chunks"] == 5

        # 4th request exceeds limit -> returns 429
        res_overflow = client.post(
            "/ingest",
            headers={"X-Admin-Key": settings.admin_api_key},
            files={"files": ("test.pdf", b"%PDF-1.4 test pdf content", "application/pdf")}
        )
        assert res_overflow.status_code == 429


def test_ingest_admin_auth_retained(client):
    """6. Existing ingestion authentication still rejects missing or incorrect admin keys with deterministic 401."""
    # Missing admin key when key is configured returns 401
    response_missing = client.post("/ingest")
    assert response_missing.status_code == 401

    # Incorrect admin key returns 401
    response_wrong = client.post("/ingest", headers={"X-Admin-Key": "wrong_key"})
    assert response_wrong.status_code == 401


def test_rate_limit_isolation(client):
    """7. Rate-limit state does not leak between unrelated tests."""
    with patch("app.api.routes.get_pipeline") as mock_get_pipeline:
        mock_pipeline = MagicMock(spec=CiteGuardPipeline)
        mock_pipeline.query.return_value = QueryResponse(
            response=CitedResponse(answer="Ans", citations=[], is_supported=True, confidence_score=0.9),
            cache_hit=False, latency_ms=10.0, retrieval_ms=5.0, generation_ms=5.0,
            tokens_used=TokenUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
            pipeline_mode="naive", retrieved_chunk_ids=[]
        )
        mock_get_pipeline.return_value = mock_pipeline
        for _ in range(5):
            client.post("/query", json={"query": "Test query"})

    limiter.reset()

    with patch("app.api.routes.get_pipeline") as mock_get_pipeline:
        mock_pipeline = MagicMock(spec=CiteGuardPipeline)
        mock_pipeline.query.return_value = QueryResponse(
            response=CitedResponse(answer="Ans", citations=[], is_supported=True, confidence_score=0.9),
            cache_hit=False, latency_ms=10.0, retrieval_ms=5.0, generation_ms=5.0,
            tokens_used=TokenUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
            pipeline_mode="naive", retrieved_chunk_ids=[]
        )
        mock_get_pipeline.return_value = mock_pipeline
        res = client.post("/query", json={"query": "Test query"})
        assert res.status_code == 200


def test_app_initialization_and_routes(client):
    """8. Existing application initialization and route registration remain correct."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_429_response_is_safe(client):
    """9. The 429 response is safe and does not expose internal exceptions or secrets."""
    with patch("app.api.routes.get_pipeline") as mock_get_pipeline:
        mock_pipeline = MagicMock(spec=CiteGuardPipeline)
        mock_pipeline.query.return_value = QueryResponse(
            response=CitedResponse(answer="Ans", citations=[], is_supported=True, confidence_score=0.9),
            cache_hit=False, latency_ms=10.0, retrieval_ms=5.0, generation_ms=5.0,
            tokens_used=TokenUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
            pipeline_mode="naive", retrieved_chunk_ids=[]
        )
        mock_get_pipeline.return_value = mock_pipeline
        for _ in range(10):
            client.post("/query", json={"query": "Test query"})

        res = client.post("/query", json={"query": "Test query"})
        assert res.status_code == 429
        data = res.json()
        assert isinstance(data, dict)
        body_str = str(data)
        assert "GROQ" not in body_str
        assert "Traceback" not in body_str
        assert "api_key" not in body_str
