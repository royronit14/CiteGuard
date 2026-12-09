"""
Stage 5 Milestone 2 Tests: Query Endpoint & Pipeline Integration

Tests for:
- POST /query endpoint
- QueryRequest validation
- QueryResponse structure
- Pipeline dependency injection
- Error handling
- No live Groq API calls during tests
"""

import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import QueryRequest, QueryResponse, CitedResponse, Citation, TokenUsage
from app.pipeline.orchestrator import CiteGuardPipeline


# Module-level fixtures
@pytest.fixture(autouse=True)
def pipeline_isolation():
    """Ensure global pipeline state is saved and restored around every test with guaranteed cleanup."""
    import app.api.dependencies as deps
    original_pipeline = deps._pipeline
    try:
        yield
    finally:
        deps._pipeline = original_pipeline


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


@pytest.fixture
def mock_pipeline():
    """Create a mock pipeline for testing."""
    pipeline = MagicMock(spec=CiteGuardPipeline)
    return pipeline


@pytest.fixture
def sample_query_response():
    """Create a sample QueryResponse for testing."""
    return QueryResponse(
        response=CitedResponse(
            answer="ACME Cloud guarantees 99.95% uptime monthly SLA.",
            citations=[
                Citation(
                    chunk_id="chunk_0",
                    source_file="acme_cloud_sla_policy.pdf",
                    page_number=1,
                    excerpt="ACME Cloud guarantees 99.95% uptime monthly SLA."
                )
            ],
            is_supported=True,
            confidence_score=0.95,
        ),
        cache_hit=False,
        latency_ms=500.0,
        retrieval_ms=100.0,
        generation_ms=400.0,
        tokens_used=TokenUsage(prompt_tokens=150, completion_tokens=50, total_tokens=200),
        pipeline_mode="hybrid_rerank",
        retrieved_chunk_ids=["chunk_0"],
    )


# ============================================================================
# Test 1: Query Endpoint Exists
# ============================================================================

class TestQueryEndpoint:
    """Tests for POST /query endpoint."""

    def test_query_endpoint_exists(self, client):
        """Verify /query endpoint exists and accepts POST."""
        response = client.get("/query")  # GET should return 405
        assert response.status_code == 405

    def test_query_endpoint_returns_405_on_get(self, client):
        """Verify GET request returns 405 Method Not Allowed."""
        response = client.get("/query")
        assert response.status_code == 405

    def test_query_endpoint_returns_openapi_schema(self, client):
        """Verify OpenAPI schema exposes /query endpoint."""
        response = client.get("/openapi.json")
        assert response.status_code == 200
        schema = response.json()
        paths = schema.get("paths", {})
        assert "/query" in paths
        assert "post" in paths["/query"]


# ============================================================================
# Test 2: QueryRequest Validation
# ============================================================================

class TestQueryRequestValidation:
    """Tests for QueryRequest schema validation."""

    def test_query_request_valid(self):
        """Verify valid QueryRequest accepts proper data."""
        request = QueryRequest(query="What is SLA uptime?")
        assert request.query == "What is SLA uptime?"
        assert request.mode == "hybrid_rerank"
        assert request.use_cache is True

    def test_query_request_mode_naive(self):
        """Verify QueryRequest accepts naive mode."""
        request = QueryRequest(query="Test", mode="naive")
        assert request.mode == "naive"

    def test_query_request_mode_hybrid_rerank(self):
        """Verify QueryRequest accepts hybrid_rerank mode."""
        request = QueryRequest(query="Test", mode="hybrid_rerank")
        assert request.mode == "hybrid_rerank"

    def test_query_request_min_length_validation(self):
        """Verify QueryRequest rejects queries under 3 chars."""
        with pytest.raises(Exception):  # ValidationError
            QueryRequest(query="ab")

    def test_query_request_max_length_validation(self):
        """Verify QueryRequest rejects queries over 1000 chars."""
        with pytest.raises(Exception):  # ValidationError
            QueryRequest(query="x" * 1001)

    def test_query_request_strips_whitespace(self):
        """Verify QueryRequest strips leading/trailing whitespace."""
        request = QueryRequest(query="  test query  ")
        assert request.query == "test query"

    def test_query_request_default_use_cache(self):
        """Verify use_cache defaults to True."""
        request = QueryRequest(query="Test")
        assert request.use_cache is True


# ============================================================================
# Test 3: QueryResponse Structure
# ============================================================================

class TestQueryResponseStructure:
    """Tests for QueryResponse structure."""

    def test_response_has_required_fields(self, sample_query_response):
        """Verify QueryResponse has all required fields."""
        assert hasattr(sample_query_response, "response")
        assert hasattr(sample_query_response, "cache_hit")
        assert hasattr(sample_query_response, "latency_ms")
        assert hasattr(sample_query_response, "retrieval_ms")
        assert hasattr(sample_query_response, "generation_ms")
        assert hasattr(sample_query_response, "tokens_used")
        assert hasattr(sample_query_response, "pipeline_mode")
        assert hasattr(sample_query_response, "retrieved_chunk_ids")

    def test_response_serialization(self, sample_query_response):
        """Verify QueryResponse serializes correctly."""
        data = sample_query_response.model_dump()
        assert "response" in data
        assert "cache_hit" in data
        assert "latency_ms" in data

    def test_response_with_cache_hit(self, sample_query_response):
        """Verify QueryResponse handles cache hits correctly."""
        response = QueryResponse(
            response=CitedResponse(
                answer="Cached answer.",
                citations=[],
                is_supported=False,
                confidence_score=0.0,
                abstention_reason="Cached abstention",
            ),
            cache_hit=True,
            latency_ms=10.0,
            retrieval_ms=0.0,
            generation_ms=0.0,
            tokens_used=TokenUsage(),
            pipeline_mode="hybrid_rerank",
            retrieved_chunk_ids=[],
        )
        assert response.cache_hit is True
        assert response.retrieval_ms == 0.0
        assert response.generation_ms == 0.0


# ============================================================================
# Test 4: Pipeline Integration
# ============================================================================

class TestPipelineIntegration:
    """Tests for pipeline integration without live API calls."""

    def test_pipeline_not_reconstructed_per_request(self, client):
        """Verify pipeline instance is reused across requests and is validly instantiated."""
        from app.api.dependencies import get_pipeline, reset_pipeline

        # Reset to ensure clean state
        reset_pipeline()

        # Get pipeline twice
        p1 = get_pipeline()
        p2 = get_pipeline()

        # Ensure pipeline was successfully retrieved and is not None (cannot pass if both are None)
        assert p1 is not None, "Pipeline instance p1 should not be None"
        assert p2 is not None, "Pipeline instance p2 should not be None"
        # Should be same instance
        assert p1 is p2, "Pipeline instances should be identical (reused)"

    def test_query_with_mocked_pipeline(self, client, mock_pipeline, sample_query_response):
        """Verify query endpoint uses pipeline correctly."""
        from app.api.dependencies import get_pipeline
        from app.main import app

        # Override the global pipeline instance
        mock_response = QueryResponse(
            response=CitedResponse(
                answer="Test answer from mock.",
                citations=[
                    Citation(
                        chunk_id="chunk_0",
                        source_file="test.pdf",
                        page_number=1,
                        excerpt="Test content",
                    )
                ],
                is_supported=True,
                confidence_score=0.9,
            ),
            cache_hit=False,
            latency_ms=100.0,
            retrieval_ms=50.0,
            generation_ms=50.0,
            tokens_used=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
            pipeline_mode="hybrid_rerank",
            retrieved_chunk_ids=["chunk_0"],
        )

        mock_pipeline.query.return_value = mock_response

        # Set the pipeline instance directly
        from app.api.dependencies import set_pipeline_instance
        set_pipeline_instance(mock_pipeline)

        try:
            response = client.post(
                "/query",
                json={"query": "Test query", "mode": "hybrid_rerank", "use_cache": False},
            )

            assert response.status_code == 200
            data = response.json()

            # Verify pipeline was called correctly
            mock_pipeline.query.assert_called_once_with(
                question="Test query",
                mode="hybrid_rerank",
                use_cache=False,
            )

            # Verify response structure from mock
            assert data["response"]["answer"] == "Test answer from mock."
            assert data["cache_hit"] is False
            assert data["pipeline_mode"] == "hybrid_rerank"

        finally:
            from app.api.dependencies import reset_pipeline
            reset_pipeline()


# ============================================================================
# Test 5: Error Handling
# ============================================================================

class TestErrorHandling:
    """Tests for error handling in query endpoint."""

    def test_unavailable_pipeline_returns_503(self, client):
        """Verify 503 when pipeline is unavailable."""
        from app.api.dependencies import reset_pipeline

        # Set pipeline to None (unavailable)
        reset_pipeline()
        # Force get_pipeline to return None by not setting it

        response = client.post(
            "/query",
            json={"query": "Test query"},
        )
        assert response.status_code == 503

    def test_internal_error_returns_500_with_sanitized_message(self, client):
        """Verify 500 response does not expose internal details."""
        from app.api.dependencies import set_pipeline_instance

        # Create a mock that raises an unexpected error
        mock_pipeline = MagicMock()
        mock_pipeline.query.side_effect = RuntimeError("Database connection failed")
        set_pipeline_instance(mock_pipeline)

        try:
            response = client.post(
                "/query",
                json={"query": "Test query"},
            )
            assert response.status_code == 500

            # Verify error details are sanitized
            data = response.json()
            assert "Database connection failed" not in str(data)
            assert "detail" in data
            assert "internal error" in data["detail"].lower() or "error occurred" in data["detail"].lower()

        finally:
            from app.api.dependencies import reset_pipeline
            reset_pipeline()


# ============================================================================
# Test 6: Abstention Handling
# ============================================================================

class TestAbstentionHandling:
    """Tests for abstention behavior in responses."""

    def test_abstention_response_structure(self, client):
        """Verify abstention responses have correct structure."""
        from app.api.dependencies import get_pipeline
        from app.main import app

        # Create abstention response
        abstention_response = QueryResponse(
            response=CitedResponse(
                answer="I cannot find information in the provided documents to answer your question.",
                citations=[],
                is_supported=False,
                confidence_score=0.0,
                abstention_reason="No relevant documents found.",
            ),
            cache_hit=False,
            latency_ms=50.0,
            retrieval_ms=30.0,
            generation_ms=20.0,
            tokens_used=TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
            pipeline_mode="hybrid_rerank",
            retrieved_chunk_ids=[],
        )

        mock_pipeline = MagicMock()
        mock_pipeline.query.return_value = abstention_response
        from app.api.dependencies import set_pipeline_instance
        set_pipeline_instance(mock_pipeline)

        response = client.post(
            "/query",
            json={"query": "Unknown question"},
        )

        assert response.status_code == 200
        data = response.json()

        # Verify abstention fields
        assert data["response"]["is_supported"] is False
        assert len(data["response"]["citations"]) == 0
        assert data["response"]["abstention_reason"] is not None

        from app.api.dependencies import reset_pipeline
        reset_pipeline()


# ============================================================================
# Test 7: No Live API Calls in Tests
# ============================================================================

class TestNoLiveAPICalls:
    """Tests to verify no live Groq API calls during automated tests."""

    def test_query_endpoint_uses_mocked_pipeline(self, client):
        """Verify query endpoint does not make live API calls with mocked pipeline."""
        from app.api.dependencies import set_pipeline_instance

        mock_pipeline = MagicMock()
        mock_pipeline.query.return_value = QueryResponse(
            response=CitedResponse(
                answer="Mocked answer - no live API",
                citations=[],
                is_supported=True,
                confidence_score=0.5,
            ),
            cache_hit=False,
            latency_ms=1.0,
            retrieval_ms=0.5,
            generation_ms=0.5,
            tokens_used=TokenUsage(),
            pipeline_mode="hybrid_rerank",
            retrieved_chunk_ids=[],
        )
        set_pipeline_instance(mock_pipeline)

        # This should NOT make a live API call
        response = client.post(
            "/query",
            json={"query": "Test", "mode": "hybrid_rerank"},
        )

        assert response.status_code == 200
        # Verify mock was called, not a real pipeline
        mock_pipeline.query.assert_called_once()

        from app.api.dependencies import reset_pipeline
        reset_pipeline()

    def test_pipeline_mode_preserved_in_response(self, client):
        """Verify pipeline mode is correctly returned in response."""
        from app.api.dependencies import set_pipeline_instance

        mock_pipeline = MagicMock()
        mock_pipeline.query.return_value = QueryResponse(
            response=CitedResponse(
                answer="Test",
                citations=[],
                is_supported=True,
                confidence_score=0.5,
            ),
            cache_hit=False,
            latency_ms=1.0,
            retrieval_ms=1.0,
            generation_ms=0.0,
            tokens_used=TokenUsage(),
            pipeline_mode="naive",
            retrieved_chunk_ids=[],
        )
        set_pipeline_instance(mock_pipeline)

        # Test naive mode
        response = client.post(
            "/query",
            json={"query": "Test", "mode": "naive"},
        )

        assert response.status_code == 200
        assert response.json()["pipeline_mode"] == "naive"

        from app.api.dependencies import reset_pipeline
        reset_pipeline()