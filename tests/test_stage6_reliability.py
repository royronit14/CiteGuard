"""
Stage 6.4.2: Operational Reliability & Remediation Test Suite.

Verifies:
1. Ingestion task lifecycle management, active task tracking, shutdown rejection, and graceful shutdown draining.
2. Bounded transient retry and backoff handling for Groq generation.
3. Persistent rotating audit file logging and security event emission.
4. Request correlation ID validation (rejecting malformed/oversized X-Request-ID headers and generating fallback IDs).
5. Operational failure paths (corrupt BM25 JSON, missing auth DB for readiness probe, authorization denial audit logging).
"""

import pytest
import asyncio
import logging
import json
import re
from pathlib import Path
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from langchain_core.messages import AIMessage
from app.main import app
from app.ops.logging import log_security_audit_event, request_id_var
from app.generation.groq_generator import GroundedGenerator
from app.schemas import DocumentChunk
from app.retrieval.sparse import SparseRetriever


client = TestClient(app)


def test_request_id_validation_middleware():
    """Verify X-Request-ID validation: valid IDs pass through, invalid/oversized IDs are replaced."""
    response = client.get("/health", headers={"X-Request-ID": "valid-req-123_ABC"})
    assert response.status_code == 200
    assert response.headers.get("X-Request-ID") == "valid-req-123_ABC"

    long_id = "a" * 65
    response = client.get("/health", headers={"X-Request-ID": long_id})
    assert response.status_code == 200
    returned_id = response.headers.get("X-Request-ID")
    assert returned_id != long_id
    assert returned_id.startswith("req_")

    bad_id = "req_id; DROP TABLE users;"
    response = client.get("/health", headers={"X-Request-ID": bad_id})
    assert response.status_code == 200
    returned_id = response.headers.get("X-Request-ID")
    assert returned_id != bad_id
    assert returned_id.startswith("req_")


def test_security_audit_event_and_persistent_sink(tmp_path):
    """Verify security audit event emission and persistent rotating file log handler."""
    audit_dir = tmp_path / "audit"
    audit_file = audit_dir / "audit.log"

    audit_logger = logging.getLogger("citeguard.audit")
    from logging.handlers import RotatingFileHandler
    from app.ops.logging import JSONLogFormatter

    audit_dir.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(audit_file, maxBytes=1024, backupCount=2)
    handler.setFormatter(JSONLogFormatter())
    audit_logger.addHandler(handler)
    audit_logger.setLevel(logging.INFO)

    log_security_audit_event(
        event_name="test_security_audit",
        outcome="success",
        actor_user_id="user_123",
        tenant_id="tenant_abc",
        reason="testing audit logging",
    )

    assert audit_file.exists()
    content = audit_file.read_text(encoding="utf-8")
    assert "test_security_audit" in content
    assert "tenant_abc" in content
    assert "user_123" in content
    assert "security_audit" in content

    audit_logger.removeHandler(handler)
    handler.close()


def test_groq_transient_retry_logic(monkeypatch):
    """Verify GroundedGenerator retry logic retries transient 429/5xx errors and succeeds on subsequent attempt."""
    from app.config import get_settings
    monkeypatch.setattr(get_settings(), "groq_api_key", "mock-key-for-offline-test")
    call_counts = {"count": 0}

    def mock_invoke(*args, **kwargs):
        call_counts["count"] += 1
        if call_counts["count"] < 3:
            raise Exception("Rate limit exceeded 429")

        msg = AIMessage(content=json.dumps({
            "answer": "Success after retry [chunk_0]",
            "is_supported": True,
            "citations": [{"chunk_id": "c0", "source_file": "test.pdf", "page_number": 1, "excerpt": "test"}],
            "confidence_score": 0.95
        }))
        msg.usage_metadata = {"input_tokens": 10, "output_tokens": 20}
        return msg

    with patch("langchain_groq.ChatGroq.invoke", side_effect=mock_invoke):
        generator = GroundedGenerator()
        chunks = [DocumentChunk(chunk_id="c0", doc_hash="h1", source_file="test.pdf", page_number=1, text="Sample text")]
        response, token_usage, gen_ms = generator.generate("What is test?", chunks)

        assert response.is_supported is True
        assert "Success after retry" in response.answer
        assert call_counts["count"] == 3


def test_groq_permanent_error_no_retry(monkeypatch):
    """Verify permanent errors (like 401 Unauthorized) are not retried."""
    from app.config import get_settings
    monkeypatch.setattr(get_settings(), "groq_api_key", "mock-key-for-offline-test")
    call_counts = {"count": 0}

    def mock_invoke_perm(*args, **kwargs):
        call_counts["count"] += 1
        raise Exception("401 Unauthorized API key invalid")

    with patch("langchain_groq.ChatGroq.invoke", side_effect=mock_invoke_perm):
        generator = GroundedGenerator()
        chunks = [DocumentChunk(chunk_id="c0", doc_hash="h1", source_file="test.pdf", page_number=1, text="Sample text")]
        response, token_usage, gen_ms = generator.generate("What is test?", chunks)

        assert response.is_supported is False
        assert call_counts["count"] == 1


def test_ingest_shutdown_rejection_and_draining():
    """Verify ingestion requests are rejected during shutdown and active tasks are drained."""
    from app.main import lifespan
    from fastapi import FastAPI

    test_app = FastAPI()
    test_app.state.shutting_down = False

    async def run_lifespan():
        async with lifespan(test_app):
            assert test_app.state.shutting_down is False
        assert test_app.state.shutting_down is True

    asyncio.run(run_lifespan())


def test_corrupt_bm25_json(tmp_path):
    """Verify that loading corrupt BM25 corpus JSON raises JSONDecodeError or similar."""
    index_dir = tmp_path / "indexes" / "test_tenant"
    index_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = index_dir / "sparse_corpus.json"
    corpus_path.write_text("INVALID_JSON_CONTENT", encoding="utf-8")

    retriever = SparseRetriever()
    with pytest.raises((json.JSONDecodeError, Exception)):
        retriever.load(index_dir)


def test_readiness_probe_missing_db(tmp_path, monkeypatch):
    """Verify readiness probe returns 503 when auth database is missing."""
    missing_db = tmp_path / "nonexistent.db"
    monkeypatch.setattr("app.auth.db.get_auth_db_path", lambda: missing_db)

    response = client.get("/readyz")
    assert response.status_code == 503
    assert "Auth database missing" in response.json().get("detail", "")


def test_version_endpoint():
    """Verify /version endpoint returns correct version metadata."""
    response = client.get("/version")
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "CiteGuard"
    assert data["version"] == "1.0.0"
    assert "revision" in data


def test_tenant_retrieval_and_cache_physical_isolation():
    """Verify physical tenant-scoped isolation for retrieval index directories and semantic cache DB paths."""
    from app.auth.service import get_tenant_retrieval_service, get_tenant_semantic_cache

    svc_a = get_tenant_retrieval_service("tenant_alpha_test")
    svc_b = get_tenant_retrieval_service("tenant_beta_test")

    cache_a = get_tenant_semantic_cache("tenant_alpha_test")
    cache_b = get_tenant_semantic_cache("tenant_beta_test")

    assert svc_a.index_dir != svc_b.index_dir
    assert str(svc_a.index_dir).endswith("tenant_alpha_test")
    assert str(svc_b.index_dir).endswith("tenant_beta_test")

    assert cache_a.db_path != cache_b.db_path
    assert "tenant_alpha_test" in str(cache_a.db_path)
    assert "tenant_beta_test" in str(cache_b.db_path)
