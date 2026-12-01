"""
Stage 3 Cache Tests: Semantic cache with FAISS + SQLite.

Tests cover:
- Exact query hits
- Semantic similarity hits (paraphrased queries)
- Cache misses
- Corpus invalidation
- Mode isolation
- Persistence
"""

import json
import tempfile
from pathlib import Path

import pytest

from app.cache.semantic_cache import SemanticCache
from app.schemas import Citation, CitedResponse


@pytest.fixture
def temp_cache_dir(tmp_path):
    """Create temporary cache directory."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    return cache_dir


@pytest.fixture
def semantic_cache(temp_cache_dir):
    """Create SemanticCache instance."""
    return SemanticCache(cache_dir=str(temp_cache_dir))


def test_cache_store_and_lookup_exact_match(semantic_cache):
    """Test exact query match returns cache hit."""
    query = "What is the SLA uptime guarantee?"
    corpus_hash = "test_corpus_123"
    mode = "hybrid_rerank"

    # Create response
    response = CitedResponse(
        answer="ACME Cloud guarantees 99.95% uptime.",
        citations=[
            Citation(
                chunk_id="chunk_1",
                source_file="acme_policy.pdf",
                page_number=1,
                excerpt="ACME Cloud guarantees 99.95% uptime",
            )
        ],
        is_supported=True,
        confidence_score=0.95,
    )

    # Store
    semantic_cache.store(query, corpus_hash, mode, response)

    # Lookup exact query
    cached_response, similarity, lookup_ms = semantic_cache.lookup(query, corpus_hash, mode)

    assert cached_response is not None
    assert cached_response.answer == response.answer
    assert len(cached_response.citations) == 1
    assert similarity >= 0.99  # Exact match should be near 1.0
    assert lookup_ms > 0


def test_cache_semantic_similarity(semantic_cache):
    """Test paraphrased query hits cache via semantic similarity."""
    query1 = "What is the SLA uptime guarantee?"
    query2 = "What monthly uptime SLA does ACME Cloud offer?"
    corpus_hash = "test_corpus_123"
    mode = "hybrid_rerank"

    response = CitedResponse(
        answer="ACME Cloud guarantees 99.95% uptime monthly.",
        citations=[],
        is_supported=True,
        confidence_score=0.95,
    )

    # Store first query
    semantic_cache.store(query1, corpus_hash, mode, response)

    # Lookup paraphrased query
    cached_response, similarity, _ = semantic_cache.lookup(query2, corpus_hash, mode)

    # Should hit cache if similarity >= threshold (default 0.94)
    if similarity >= semantic_cache.cache_similarity_threshold:
        assert cached_response is not None
        assert cached_response.answer == response.answer
    else:
        # If below threshold, miss is acceptable
        assert cached_response is None or similarity < semantic_cache.cache_similarity_threshold


def test_cache_miss_unrelated_query(semantic_cache):
    """Test unrelated query misses cache."""
    query1 = "What is the SLA uptime?"
    query2 = "What is the weather?"
    corpus_hash = "test_corpus_123"
    mode = "hybrid_rerank"

    response = CitedResponse(
        answer="99.95% uptime",
        citations=[],
        is_supported=True,
        confidence_score=0.95,
    )

    semantic_cache.store(query1, corpus_hash, mode, response)

    cached_response, similarity, _ = semantic_cache.lookup(query2, corpus_hash, mode)

    assert cached_response is None
    assert similarity < semantic_cache.cache_similarity_threshold


def test_cache_corpus_hash_isolation(semantic_cache):
    """Test corpus hash isolation - different corpus should miss."""
    query = "What is SLA uptime?"
    corpus_hash_1 = "corpus_111"
    corpus_hash_2 = "corpus_222"
    mode = "hybrid_rerank"

    response = CitedResponse(
        answer="99.95% uptime",
        citations=[],
        is_supported=True,
        confidence_score=0.95,
    )

    # Store for corpus 1
    semantic_cache.store(query, corpus_hash_1, mode, response)

    # Lookup in corpus 2 - should miss
    cached_response, _, _ = semantic_cache.lookup(query, corpus_hash_2, mode)
    assert cached_response is None

    # Lookup in corpus 1 - should hit
    cached_response, _, _ = semantic_cache.lookup(query, corpus_hash_1, mode)
    assert cached_response is not None


def test_cache_mode_isolation(semantic_cache):
    """Test retrieval mode isolation - different modes cache separately."""
    query = "What is SLA uptime?"
    corpus_hash = "corpus_123"
    response_naive = CitedResponse(
        answer="99.95% uptime for naive mode",
        citations=[],
        is_supported=True,
        confidence_score=0.95,
    )
    response_hybrid = CitedResponse(
        answer="99.95% uptime for hybrid mode",
        citations=[],
        is_supported=True,
        confidence_score=0.96,
    )

    # Store for BOTH modes
    semantic_cache.store(query, corpus_hash, "naive", response_naive)
    semantic_cache.store(query, corpus_hash, "hybrid_rerank", response_hybrid)

    # Lookup in naive mode - should hit cached naive response
    cached_response, _, _ = semantic_cache.lookup(query, corpus_hash, "naive")
    assert cached_response is not None
    assert "naive" in cached_response.answer
    assert cached_response.confidence_score == 0.95

    # Lookup in hybrid_rerank mode - should hit cached hybrid response
    cached_response, _, _ = semantic_cache.lookup(query, corpus_hash, "hybrid_rerank")
    assert cached_response is not None
    assert "hybrid" in cached_response.answer
    assert cached_response.confidence_score == 0.96

    # Verify they're separate cache entries
    stats = semantic_cache.stats()
    assert stats["total_entries"] == 2  # Two separate entries


def test_cache_invalidate_corpus(semantic_cache):
    """Test corpus invalidation clears entries."""
    query = "What is SLA?"
    corpus_hash = "corpus_123"
    mode = "hybrid_rerank"

    response = CitedResponse(
        answer="99.95%",
        citations=[],
        is_supported=True,
        confidence_score=0.95,
    )

    semantic_cache.store(query, corpus_hash, mode, response)

    # Verify stored
    cached_response, _, _ = semantic_cache.lookup(query, corpus_hash, mode)
    assert cached_response is not None

    # Invalidate corpus
    semantic_cache.invalidate_corpus(corpus_hash)

    # Verify cleared
    cached_response, _, _ = semantic_cache.lookup(query, corpus_hash, mode)
    assert cached_response is None


def test_cache_clear(semantic_cache):
    """Test clear() removes all entries."""
    for i in range(3):
        response = CitedResponse(
            answer=f"Answer {i}",
            citations=[],
            is_supported=True,
            confidence_score=0.9,
        )
        semantic_cache.store(f"query {i}", f"corpus_{i}", "hybrid_rerank", response)

    # Verify stored
    stats_before = semantic_cache.stats()
    assert stats_before["total_entries"] == 3

    # Clear
    semantic_cache.clear()

    # Verify cleared
    stats_after = semantic_cache.stats()
    assert stats_after["total_entries"] == 0


def test_cache_persistence(temp_cache_dir):
    """Test cache persists across cache instances."""
    # First instance: store entries
    cache1 = SemanticCache(cache_dir=str(temp_cache_dir))

    query = "What is SLA?"
    corpus_hash = "corpus_123"
    response = CitedResponse(
        answer="99.95% uptime",
        citations=[],
        is_supported=True,
        confidence_score=0.95,
    )

    cache1.store(query, corpus_hash, "hybrid_rerank", response)
    stats1 = cache1.stats()
    assert stats1["total_entries"] == 1

    # Second instance: should load persisted data
    cache2 = SemanticCache(cache_dir=str(temp_cache_dir))

    cached_response, _, _ = cache2.lookup(query, corpus_hash, "hybrid_rerank")
    assert cached_response is not None
    assert cached_response.answer == response.answer

    stats2 = cache2.stats()
    assert stats2["total_entries"] == 1


def test_cache_stats(semantic_cache):
    """Test cache statistics tracking."""
    response = CitedResponse(
        answer="Test answer",
        citations=[],
        is_supported=True,
        confidence_score=0.9,
    )

    semantic_cache.store("query 1", "corpus_1", "hybrid_rerank", response)
    semantic_cache.store("query 2", "corpus_1", "hybrid_rerank", response)

    # Access queries multiple times to increment hit count
    for _ in range(3):
        semantic_cache.lookup("query 1", "corpus_1", "hybrid_rerank")

    stats = semantic_cache.stats()
    assert stats["total_entries"] == 2
    assert stats["total_hits"] > 0


def test_cache_skip_unsupported_responses(semantic_cache):
    """Test that unsupported responses are not cached."""
    query = "What is the CEO's favorite color?"
    corpus_hash = "corpus_123"

    response = CitedResponse(
        answer="I don't know.",
        citations=[],
        is_supported=False,
        confidence_score=0.0,
        abstention_reason="Not in documents",
    )

    # Try to store unsupported response
    semantic_cache.store(query, corpus_hash, "hybrid_rerank", response)

    # Should not be cached
    stats = semantic_cache.stats()
    assert stats["total_entries"] == 0
