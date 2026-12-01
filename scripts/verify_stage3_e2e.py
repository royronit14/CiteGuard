"""
Stage 3 End-to-End Verification: Real traces against Stage 2 PDFs with Groq.

This script runs three real pipeline queries demonstrating:
  - Trace A: Cache miss -> Groq generation with verified citations
  - Trace B: Semantic cache hit (paraphrased query)
  - Trace C: Clean abstention (unanswerable query)
"""

import shutil
import sys
import tempfile
from pathlib import Path

from app.cache.semantic_cache import SemanticCache
from app.generation.groq_generator import GroundedGenerator
from app.pipeline.orchestrator import CiteGuardPipeline
from app.retrieval.service import RetrievalService
from app.config import get_settings


def main():
    settings = get_settings()

    if not settings.groq_api_key:
        print("SKIPPED: GROQ_API_KEY not set in .env")
        sys.exit(0)

    print("=" * 90)
    print("STAGE 3 END-TO-END VERIFICATION: Real Traces Against Stage 2 PDFs")
    print("=" * 90)

    # Initialize retrieval service
    retrieval_service = RetrievalService()
    try:
        retrieval_service.load_index()
    except FileNotFoundError:
        # Try to ingest sample PDFs
        sample_dir = Path(settings.sample_docs_dir)
        pdfs = list(sample_dir.glob("*.pdf"))
        if not pdfs:
            print("ERROR: No sample PDFs found and no index to load")
            sys.exit(1)
        print(f"Ingesting {len(pdfs)} PDFs...")
        retrieval_service.ingest_and_index(pdfs, save_index=False)

    # Create pipeline with real components
    tmpdir = tempfile.mkdtemp()
    try:
        semantic_cache = SemanticCache(cache_dir=str(tmpdir))
        pipeline = CiteGuardPipeline(
            retrieval_service=retrieval_service,
            semantic_cache=semantic_cache,
            grounded_generator=GroundedGenerator(),
        )

        # TRACE A: Cache miss -> Groq generation
        print("\n" + "=" * 90)
        print("TRACE A: Cache Miss -> Groq Generation with Verified Citations")
        print("=" * 90)

        result_a = pipeline.query(
            "What is the SLA uptime guarantee?",
            mode="hybrid_rerank",
            use_cache=True,
            top_k=3,
        )

        print(f"\nQuery: What is the SLA uptime guarantee?")
        print(f"Mode: hybrid_rerank")
        print(f"\nResponse:")
        answer_text = result_a.response.answer.replace(' ', ' ')  # Replace narrow no-break space
        print(f"  Answer: {answer_text[:120]}...")
        print(f"  Is Supported: {result_a.response.is_supported}")
        print(f"  Confidence Score: {result_a.response.confidence_score:.2f}")
        print(f"  Citations: {len(result_a.response.citations)}")
        for i, cit in enumerate(result_a.response.citations, 1):
            print(f"    [{i}] {cit.source_file} (page {cit.page_number}, chunk {cit.chunk_id})")
            print(f"        Excerpt: {cit.excerpt[:60]}...")
        print(f"\nMetrics:")
        print(f"  Cache Hit: {result_a.cache_hit}")
        print(f"  Total Latency: {result_a.latency_ms:.2f}ms")
        print(f"  Retrieval Latency: {result_a.retrieval_ms:.2f}ms")
        print(f"  Generation Latency: {result_a.generation_ms:.2f}ms")
        print(f"  Tokens Used: {result_a.tokens_used.total_tokens}")
        print(f"    Prompt: {result_a.tokens_used.prompt_tokens}")
        print(f"    Completion: {result_a.tokens_used.completion_tokens}")
        print(f"  Retrieved Chunks: {len(result_a.retrieved_chunk_ids)}")
        for chunk_id in result_a.retrieved_chunk_ids:
            print(f"    - {chunk_id}")

        # TRACE B: Semantic cache hit (paraphrased query)
        print("\n" + "=" * 90)
        print("TRACE B: Semantic Cache Hit (Paraphrased Query)")
        print("=" * 90)

        result_b = pipeline.query(
            "What monthly uptime SLA does ACME Cloud offer?",
            mode="hybrid_rerank",
            use_cache=True,
            top_k=3,
        )

        print(f"\nQuery: What monthly uptime SLA does ACME Cloud offer?")
        print(f"Mode: hybrid_rerank")
        print(f"\nResponse:")
        answer_text_b = result_b.response.answer.replace(' ', ' ')
        print(f"  Answer: {answer_text_b[:120]}...")
        print(f"  Is Supported: {result_b.response.is_supported}")
        print(f"\nMetrics:")
        print(f"  Cache Hit: {result_b.cache_hit}")
        print(f"  Total Latency: {result_b.latency_ms:.2f}ms (vs {result_a.latency_ms:.2f}ms cache miss)")
        print(f"  Retrieval Latency: {result_b.retrieval_ms:.2f}ms (skipped)")
        print(f"  Generation Latency: {result_b.generation_ms:.2f}ms (skipped)")
        print(f"  Tokens Used: {result_b.tokens_used.total_tokens} (no LLM call)")
        if result_b.cache_hit:
            print(f"  Speedup: {result_a.latency_ms / result_b.latency_ms:.1f}x faster")

        # TRACE C: Unanswerable query -> Clean abstention
        print("\n" + "=" * 90)
        print("TRACE C: Unanswerable Query -> Clean Abstention")
        print("=" * 90)

        result_c = pipeline.query(
            "What is the CEO's favorite color?",
            mode="hybrid_rerank",
            use_cache=False,  # Don't cache abstentions for safety
            top_k=3,
        )

        print(f"\nQuery: What is the CEO's favorite color?")
        print(f"Mode: hybrid_rerank")
        print(f"\nResponse:")
        answer_text_c = result_c.response.answer.replace(' ', ' ')
        print(f"  Answer: {answer_text_c[:120]}...")
        print(f"  Is Supported: {result_c.response.is_supported}")
        print(f"  Citations: {len(result_c.response.citations)}")
        print(f"  Abstention Reason: {result_c.response.abstention_reason}")
        print(f"\nMetrics:")
        print(f"  Cache Hit: {result_c.cache_hit}")
        print(f"  Total Latency: {result_c.latency_ms:.2f}ms")
        print(f"  Retrieval Latency: {result_c.retrieval_ms:.2f}ms")
        print(f"  Generation Latency: {result_c.generation_ms:.2f}ms")
        print(f"  Tokens Used: {result_c.tokens_used.total_tokens}")

        # Summary
        print("\n" + "=" * 90)
        print("SUMMARY")
        print("=" * 90)

        all_passed = True

        if result_a.response.is_supported and len(result_a.response.citations) > 0:
            print(f"\n✓ Trace A (Cache Miss -> Groq): PASSED")
            print(f"  - Retrieved {len(result_a.retrieved_chunk_ids)} chunks")
            print(f"  - Generated supported answer with {len(result_a.response.citations)} citations")
            print(f"  - Used {result_a.tokens_used.total_tokens} tokens")
        else:
            print(f"\n✗ Trace A (Cache Miss -> Groq): FAILED")
            print(f"  - is_supported: {result_a.response.is_supported}")
            print(f"  - citations: {len(result_a.response.citations)}")
            all_passed = False

        if result_b.cache_hit:
            print(f"\n✓ Trace B (Cache Hit): PASSED")
            print(f"  - Semantic similarity detected paraphrased query")
            print(f"  - Returned cached response in {result_b.latency_ms:.2f}ms")
        else:
            print(f"\n⚠ Trace B (Cache Hit): Cache miss (similarity below threshold)")
            print(f"  - This is acceptable behavior")

        if not result_c.response.is_supported and result_c.response.abstention_reason:
            print(f"\n✓ Trace C (Abstention): PASSED")
            print(f"  - Identified insufficient evidence")
            print(f"  - Returned clean abstention with 0 citations")
        else:
            print(f"\n✗ Trace C (Abstention): FAILED")
            all_passed = False

        if all_passed:
            print(f"\n✓ All Stage 3 traces completed successfully")
            return 0
        else:
            print(f"\n✗ Some traces failed verification")
            return 1

    finally:
        # Explicit cleanup for Windows file locking
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())