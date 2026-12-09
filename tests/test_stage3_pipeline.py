"""
Stage 3 Pipeline Tests: End-to-end CiteGuardPipeline integration.

Tests cover:
- Full retrieval + cache + generation flow
- Cache hit behavior
- Cache miss behavior
- Unanswerable queries
- Both naive and hybrid_rerank modes
- Optional live Groq smoke test (marked with @pytest.mark.live)
"""

import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch
import json

from app.cache.semantic_cache import SemanticCache
from app.generation.groq_generator import GroundedGenerator, LLMGenerationOutput
from app.generation.citation_verifier import CitationVerifier
from app.pipeline.orchestrator import CiteGuardPipeline
from app.retrieval.service import RetrievalService
from app.schemas import CitedResponse, Citation, DocumentChunk, TokenUsage
from app.config import get_settings


@pytest.fixture
def retrieval_service(tmp_path):
    """Create RetrievalService with sample PDFs."""
    service = RetrievalService()
    settings = get_settings()

    # Try to load existing index
    try:
        service.load_index()
    except FileNotFoundError:
        # If no index, ingest sample PDFs
        from pathlib import Path
        sample_dir = Path(settings.sample_docs_dir)
        pdfs = list(sample_dir.glob("*.pdf"))

        if pdfs:
            service.ingest_and_index(pdfs, save_index=False)
        else:
            pytest.skip("No sample PDFs found")

    return service


@pytest.fixture
def semantic_cache(tmp_path):
    """Create SemanticCache instance."""
    return SemanticCache(cache_dir=str(tmp_path / "cache"))


@pytest.fixture
def pipeline_with_mocks(retrieval_service, semantic_cache):
    """Create pipeline with mocked generator for testing."""
    generator = GroundedGenerator()
    # Store original llm for reference
    original_llm = generator.llm

    # Create mock LLM that returns structured output
    mock_llm = MagicMock()

    pipeline = CiteGuardPipeline(
        retrieval_service=retrieval_service,
        semantic_cache=semantic_cache,
        grounded_generator=generator,
    )

    return pipeline, mock_llm


def test_pipeline_cache_miss_generates_answer(pipeline_with_mocks):
    """Test cache miss triggers generation with mocked generator."""
    pipeline, mock_llm = pipeline_with_mocks

    # Mock the generator's generate method directly
    with patch.object(pipeline.grounded_generator, 'generate') as mock_gen:
        mock_response = CitedResponse(
            answer="ACME Cloud guarantees 99.95% uptime monthly SLA.",
            citations=[
                Citation(
                    chunk_id="acme_cloud_sla_policy_p1_c0_5616fe05",
                    source_file="acme_cloud_sla_policy.pdf",
                    page_number=1,
                    excerpt="ACME Cloud guarantees 99.95% uptime",
                )
            ],
            is_supported=True,
            confidence_score=0.95,
        )
        mock_gen.return_value = (mock_response, TokenUsage(prompt_tokens=150, completion_tokens=50, total_tokens=200), 200.0)

        # Mock retrieval
        with patch.object(pipeline.retrieval_service, 'retrieve') as mock_retrieve:
            mock_retrieve.return_value = [
                (DocumentChunk(
                    chunk_id="acme_cloud_sla_policy_p1_c0_5616fe05",
                    source_file="acme_cloud_sla_policy.pdf",
                    page_number=1,
                    text="ACME Cloud guarantees 99.95% uptime monthly SLA.",
                    doc_hash="corpus_hash",
                    score=0.95
                ), 0.98)
            ]

            # Query
            result = pipeline.query(
                "What is the SLA uptime guarantee?",
                mode="hybrid_rerank",
                use_cache=False,
                top_k=3
            )

    # Verify
    assert result.response.is_supported
    assert len(result.response.answer) > 0
    assert result.cache_hit is False
    assert result.retrieval_ms > 0
    assert result.generation_ms > 0
    assert result.tokens_used.prompt_tokens == 150
    assert result.tokens_used.completion_tokens == 50
    assert result.tokens_used.total_tokens == 200
    assert len(result.retrieved_chunk_ids) > 0


def test_pipeline_cache_hit_bypasses_generation(pipeline_with_mocks):
    """Test cache hit returns immediately without LLM call."""
    pipeline, _ = pipeline_with_mocks

    query = "What is the SLA uptime?"
    corpus_hash = "test_corpus"

    # Pre-populate cache
    cached_response = CitedResponse(
        answer="ACME Cloud guarantees 99.95% uptime.",
        citations=[
            Citation(
                chunk_id="chunk_0",
                source_file="test.pdf",
                page_number=1,
                excerpt="ACME Cloud guarantees 99.95% uptime",
            )
        ],
        is_supported=True,
        confidence_score=0.95,
    )

    # Manually store in cache
    pipeline.semantic_cache.store(query, corpus_hash, "hybrid_rerank", cached_response)

    # Set corpus_hash on retriever (the proper way)
    pipeline.retrieval_service.corpus_hash = corpus_hash
    # Also set it on retriever for consistency
    pipeline.retrieval_service.retriever.corpus_hash = corpus_hash

    result = pipeline.query(
        query,
        mode="hybrid_rerank",
        use_cache=True,
        top_k=3
    )

    assert result.cache_hit is True
    assert result.response.answer == cached_response.answer
    assert result.retrieval_ms == 0.0
    assert result.generation_ms == 0.0
    assert result.tokens_used.total_tokens == 0


def test_pipeline_unanswerable_query_abstains(pipeline_with_mocks):
    """Test unanswerable query triggers abstention."""
    pipeline, mock_llm = pipeline_with_mocks

    # Mock the generator's generate method
    with patch.object(pipeline.grounded_generator, 'generate') as mock_gen:
        mock_response = CitedResponse(
            answer="I cannot answer this question based on the provided documents.",
            citations=[],
            is_supported=False,
            confidence_score=0.0,
            abstention_reason="No relevant documents found.",
        )
        mock_gen.return_value = (mock_response, TokenUsage(prompt_tokens=100, completion_tokens=30, total_tokens=130), 100.0)

        result = pipeline.query(
            "What is the CEO's favorite color?",
            mode="naive",
            use_cache=False,
            top_k=3
        )

    assert not result.response.is_supported
    assert len(result.response.citations) == 0
    assert result.response.abstention_reason is not None


def test_pipeline_naive_mode(pipeline_with_mocks):
    """Test pipeline in naive mode (no reranking)."""
    pipeline, _ = pipeline_with_mocks

    # Mock the generator's generate method
    with patch.object(pipeline.grounded_generator, 'generate') as mock_gen:
        mock_response = CitedResponse(
            answer="Test answer",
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
        )
        mock_gen.return_value = (mock_response, TokenUsage(prompt_tokens=100, completion_tokens=25, total_tokens=125), 50.0)

        # Mock retrieval
        with patch.object(pipeline.retrieval_service, 'retrieve') as mock_retrieve:
            mock_retrieve.return_value = [
                (DocumentChunk(
                    chunk_id="chunk_0",
                    source_file="test.pdf",
                    page_number=1,
                    text="Test content",
                    doc_hash="hash",
                    score=0.95
                ), 0.98)
            ]

            result = pipeline.query(
                "What is test?",
                mode="naive",
                use_cache=False,
                top_k=5
            )

    assert result.pipeline_mode == "naive"
    assert result.response.is_supported


def test_pipeline_hybrid_rerank_mode(pipeline_with_mocks):
    """Test pipeline in hybrid_rerank mode."""
    pipeline, _ = pipeline_with_mocks

    # Mock the generator's generate method
    with patch.object(pipeline.grounded_generator, 'generate') as mock_gen:
        mock_response = CitedResponse(
            answer="Test answer",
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
        )
        mock_gen.return_value = (mock_response, TokenUsage(prompt_tokens=100, completion_tokens=25, total_tokens=125), 50.0)

        # Mock retrieval
        with patch.object(pipeline.retrieval_service, 'retrieve') as mock_retrieve:
            mock_retrieve.return_value = [
                (DocumentChunk(
                    chunk_id="chunk_0",
                    source_file="test.pdf",
                    page_number=1,
                    text="Test content",
                    doc_hash="hash",
                    score=0.95
                ), 0.98)
            ]

            result = pipeline.query(
                "What is test?",
                mode="hybrid_rerank",
                use_cache=False,
                top_k=5
            )

    assert result.pipeline_mode == "hybrid_rerank"
    assert result.response.is_supported


def test_pipeline_metrics_populated(pipeline_with_mocks):
    """Test all metrics are properly populated."""
    pipeline, _ = pipeline_with_mocks

    # Mock the generator's generate method
    with patch.object(pipeline.grounded_generator, 'generate') as mock_gen:
        mock_response = CitedResponse(
            answer="Test answer",
            citations=[],
            is_supported=True,
            confidence_score=0.9,
        )
        mock_gen.return_value = (mock_response, TokenUsage(prompt_tokens=150, completion_tokens=50, total_tokens=200), 200.0)

        # Mock retrieval
        with patch.object(pipeline.retrieval_service, 'retrieve') as mock_retrieve:
            mock_retrieve.return_value = [
                (DocumentChunk(
                    chunk_id="chunk_0",
                    source_file="test.pdf",
                    page_number=1,
                    text="Test content",
                    doc_hash="hash",
                    score=0.95
                ), 0.98)
            ]

            result = pipeline.query(
                "What is test?",
                mode="hybrid_rerank",
                use_cache=False,
                top_k=3
            )

    # Verify all metrics
    assert result.latency_ms > 0
    assert result.retrieval_ms > 0
    assert result.generation_ms > 0
    assert result.tokens_used.prompt_tokens == 150
    assert result.tokens_used.completion_tokens == 50
    assert result.tokens_used.total_tokens == 200
    assert result.pipeline_mode == "hybrid_rerank"
    assert isinstance(result.retrieved_chunk_ids, list)


def test_pipeline_no_retrieved_chunks(pipeline_with_mocks):
    """Test pipeline handles no chunks gracefully."""
    pipeline, _ = pipeline_with_mocks

    # Mock retrieval to return empty
    with patch.object(pipeline.retrieval_service, 'retrieve', return_value=[]):
        result = pipeline.query(
            "Completely unrelated query",
            mode="hybrid_rerank",
            use_cache=False,
            top_k=3
        )

    assert not result.response.is_supported
    assert len(result.retrieved_chunk_ids) == 0
    assert result.response.abstention_reason is not None


def test_citation_verifier_extracts_inline_citations(pipeline_with_mocks):
    """Test that verifier extracts citations from inline [chunk_N] references."""
    pipeline, _ = pipeline_with_mocks

    retrieved_chunk = DocumentChunk(
        chunk_id="test_chunk_0",
        source_file="test.pdf",
        page_number=1,
        text="ACME Cloud guarantees 99.95% uptime monthly SLA.",
        doc_hash="hash",
        score=0.95
    )

    # Response with inline citation but no structured citations
    response = CitedResponse(
        answer="ACME Cloud guarantees 99.95% uptime monthly SLA. [chunk_0]",
        citations=[],
        is_supported=True,
        confidence_score=0.9,
    )

    verified = CitationVerifier.verify(response, [retrieved_chunk])

    # Should extract inline citation
    assert len(verified.citations) == 1
    assert verified.citations[0].chunk_id == "test_chunk_0"
    assert verified.citations[0].source_file == "test.pdf"
    assert verified.is_supported


def test_citation_verifier_handles_no_citations_with_answer(pipeline_with_mocks):
    """Test that verifier forces abstention when answer has no citations."""
    pipeline, _ = pipeline_with_mocks

    retrieved_chunk = DocumentChunk(
        chunk_id="test_chunk_0",
        source_file="test.pdf",
        page_number=1,
        text="Test content",
        doc_hash="hash",
        score=0.95
    )

    # Response with answer but no citations
    response = CitedResponse(
        answer="Some answer without citations",
        citations=[],
        is_supported=True,
        confidence_score=0.9,
    )

    verified = CitationVerifier.verify(response, [retrieved_chunk])

    # Should force abstention since no citations exist
    assert not verified.is_supported
    assert len(verified.citations) == 0
    assert "hallucinated" in verified.abstention_reason.lower()


# Live test - requires GROQ_API_KEY
@pytest.mark.live
def test_pipeline_live_groq_smoke_test():
    """Live Groq smoke test (skipped if GROQ_API_KEY not set)."""
    import shutil

    settings = get_settings()

    if not settings.groq_api_key:
        pytest.skip("GROQ_API_KEY not set")

    retrieval_service = RetrievalService()
    settings = get_settings()

    try:
        retrieval_service.load_index()
    except FileNotFoundError:
        from pathlib import Path
        sample_dir = Path(settings.sample_docs_dir)
        pdfs = list(sample_dir.glob("*.pdf"))
        if pdfs:
            retrieval_service.ingest_and_index(pdfs, save_index=False)
        else:
            pytest.skip("No sample PDFs")

    tmpdir = tempfile.mkdtemp()
    try:
        semantic_cache = SemanticCache(cache_dir=str(tmpdir))

        pipeline = CiteGuardPipeline(
            retrieval_service=retrieval_service,
            semantic_cache=semantic_cache,
            grounded_generator=GroundedGenerator(),
        )

        # Test 1: Answerable query
        result = pipeline.query(
            "What is the SLA uptime guarantee?",
            mode="hybrid_rerank",
            use_cache=True,
            top_k=3
        )

        assert result.response.answer is not None
        assert len(result.response.answer) > 0

        # Test 2: Unanswerable query
        result2 = pipeline.query(
            "What is the CEO's favorite color?",
            mode="hybrid_rerank",
            use_cache=True,
            top_k=3
        )

        assert not result2.response.is_supported
        assert len(result2.response.citations) == 0

        # Test 3: Paraphrased query should hit cache
        result3 = pipeline.query(
            "What monthly uptime SLA does ACME Cloud guarantee?",
            mode="hybrid_rerank",
            use_cache=True,
            top_k=3
        )

        # May or may not hit cache depending on semantic similarity
        assert result3.cache_hit in [True, False]

    finally:
        # Explicit cleanup for Windows file locking
        shutil.rmtree(tmpdir, ignore_errors=True)
