"""
CiteGuard Pipeline: Unified orchestrator combining retrieval, caching, and generation.

Single entry point for complete query -> answer -> citations flow.
"""

import logging
import time
from typing import Literal, Optional

from app.cache.semantic_cache import SemanticCache
from app.generation.groq_generator import GroundedGenerator
from app.generation.citation_verifier import CitationVerifier
from app.retrieval.service import RetrievalService
from app.schemas import CitedResponse, QueryResponse, TokenUsage

logger = logging.getLogger(__name__)


class CiteGuardPipeline:
    """Unified pipeline: retrieval -> cache -> generation -> citations."""

    def __init__(
        self,
        retrieval_service: Optional[RetrievalService] = None,
        semantic_cache: Optional[SemanticCache] = None,
        grounded_generator: Optional[GroundedGenerator] = None,
    ):
        """
        Initialize pipeline with dependency injection.

        Args:
            retrieval_service: RetrievalService instance
            semantic_cache: SemanticCache instance
            grounded_generator: GroundedGenerator instance
        """
        self.retrieval_service = retrieval_service or RetrievalService()
        self.semantic_cache = semantic_cache or SemanticCache()
        self.grounded_generator = grounded_generator or GroundedGenerator()
        self.citation_verifier = CitationVerifier()

    def query(
        self,
        question: str,
        mode: Literal["naive", "hybrid_rerank"] = "hybrid_rerank",
        use_cache: bool = True,
        top_k: int = 5,
    ) -> QueryResponse:
        """
        Execute complete pipeline: validate -> cache lookup -> retrieve -> generate -> verify -> cache store.

        Args:
            question: User question
            mode: Retrieval mode
            use_cache: Use semantic cache
            top_k: Number of retrieved chunks

        Returns:
            QueryResponse with answer, citations, and metadata
        """
        pipeline_start = time.perf_counter()

        # Validate inputs
        if not self.retrieval_service.is_ready():
            raise ValueError("RetrievalService not initialized. Call load_index() or ingest_and_index() first.")

        # Get corpus hash from RetrievalService (primary source of truth)
        corpus_hash = self.retrieval_service.corpus_hash
        if corpus_hash is None:
            # Fallback: derive from first chunk's doc_hash
            first_chunk = next(iter(self.retrieval_service.retriever.chunks_map.values()), None)
            corpus_hash = first_chunk.doc_hash if first_chunk else "unknown"

        # Try cache lookup
        cache_hit = False
        retrieval_ms = 0.0
        generation_ms = 0.0
        cache_similarity = 0.0
        retrieved_chunks = []
        tokens_used = TokenUsage()

        if use_cache:
            cached_response, similarity, lookup_ms = self.semantic_cache.lookup(
                question, corpus_hash, mode
            )
            if cached_response is not None:
                cache_hit = True
                cache_similarity = similarity
                pipeline_ms = max(0.01, (time.perf_counter() - pipeline_start) * 1000)

                logger.info(f"Pipeline complete (cache hit): {pipeline_ms:.2f}ms")

                return QueryResponse(
                    response=cached_response,
                    cache_hit=True,
                    latency_ms=pipeline_ms,
                    retrieval_ms=0.0,
                    generation_ms=0.0,
                    tokens_used=TokenUsage(),
                    pipeline_mode=mode,
                    retrieved_chunk_ids=[],
                )

        # Cache miss: retrieve
        logger.info(f"Cache miss. Retrieving chunks (mode={mode}, top_k={top_k})...")
        retrieval_start = time.perf_counter()

        try:
            retrieved_chunks = self.retrieval_service.retrieve(
                question, mode=mode, top_k=top_k
            )
            # Convert (chunk, score) tuples to chunks with scores
            chunks_with_scores = [chunk for chunk, _ in retrieved_chunks]
            retrieval_ms = max(0.01, (time.perf_counter() - retrieval_start) * 1000)
        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            retrieval_ms = max(0.01, (time.perf_counter() - retrieval_start) * 1000)

            response = CitedResponse(
                answer="Error: Failed to retrieve relevant documents.",
                citations=[],
                is_supported=False,
                confidence_score=0.0,
                abstention_reason=f"Retrieval error: {type(e).__name__}",
            )

            pipeline_ms = max(0.01, (time.perf_counter() - pipeline_start) * 1000)
            return QueryResponse(
                response=response,
                cache_hit=False,
                latency_ms=pipeline_ms,
                retrieval_ms=retrieval_ms,
                generation_ms=0.0,
                tokens_used=TokenUsage(),
                pipeline_mode=mode,
                retrieved_chunk_ids=[],
            )

        if not chunks_with_scores:
            logger.warning("No chunks retrieved. Abstaining.")
            response = CitedResponse(
                answer="I cannot find information in the provided documents to answer your question.",
                citations=[],
                is_supported=False,
                confidence_score=0.0,
                abstention_reason="No relevant documents found.",
            )

            pipeline_ms = max(0.01, (time.perf_counter() - pipeline_start) * 1000)
            return QueryResponse(
                response=response,
                cache_hit=False,
                latency_ms=pipeline_ms,
                retrieval_ms=retrieval_ms,
                generation_ms=0.0,
                tokens_used=TokenUsage(),
                pipeline_mode=mode,
                retrieved_chunk_ids=[],
            )

        # Generate
        logger.info(f"Generating response from {len(chunks_with_scores)} chunks...")
        generation_start = time.perf_counter()

        response, tokens_used, generation_ms = self.grounded_generator.generate(
            question, chunks_with_scores
        )

        # Verify citations
        logger.info("Verifying citations...")
        response = self.citation_verifier.verify(response, chunks_with_scores)

        # Store in cache
        if use_cache:
            self.semantic_cache.store(question, corpus_hash, mode, response)

        pipeline_ms = max(0.01, (time.perf_counter() - pipeline_start) * 1000)
        retrieved_chunk_ids = [chunk.chunk_id for chunk in chunks_with_scores]

        logger.info(
            f"Pipeline complete: {pipeline_ms:.2f}ms "
            f"(retrieval={retrieval_ms:.2f}ms, generation={generation_ms:.2f}ms, "
            f"tokens={tokens_used.total_tokens})"
        )

        return QueryResponse(
            response=response,
            cache_hit=False,
            latency_ms=pipeline_ms,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            tokens_used=tokens_used,
            pipeline_mode=mode,
            retrieved_chunk_ids=retrieved_chunk_ids,
        )
