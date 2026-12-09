"""
Stage 4: Deterministic Graders

Fast, zero-cost evaluators for Citation Precision, Source Recall,
Abstention Accuracy, Fact Coverage, and Schema Validity.
"""

import logging
import re
from typing import Optional

from evals.schemas import DeterministicMetrics, EvalCase, ExpectedSource
from app.schemas import CitedResponse, DocumentChunk, TokenUsage

logger = logging.getLogger(__name__)


class DeterministicGraders:
    """Collection of deterministic evaluation metrics."""

    @staticmethod
    def citation_precision(
        response: CitedResponse,
        documents_map: dict,  # chunk_id -> DocumentChunk
    ) -> float:
        """
        Fraction of returned citations that match valid retrieved chunks.

        A citation is valid if:
        1. chunk_id exists in documents_map
        2. source_file matches
        3. page_number matches
        4. excerpt is in chunk text
        """
        if not response.citations:
            return 0.0

        valid_count = 0
        for citation in response.citations:
            chunk = documents_map.get(citation.chunk_id)
            if chunk is None:
                continue
            if (
                citation.source_file == chunk.source_file
                and citation.page_number == chunk.page_number
                and citation.excerpt in chunk.text
            ):
                valid_count += 1

        return valid_count / len(response.citations) if response.citations else 0.0

    @staticmethod
    def source_recall(
        response: CitedResponse,
        documents_map: dict,  # chunk_id -> DocumentChunk
        chunk_order: list,  # Ordered list of chunk_ids for ranking
        expected_sources: list[ExpectedSource],
        k: int = 5,
    ) -> float:
        """
        Hit@k: Whether expected (source_file, page_number) pairs appear in top-k retrieved chunks.
        """
        if not expected_sources:
            return 1.0  # No expectations = perfect recall

        # Get unique (source_file, page_number) from top-k chunks
        retrieved_sources = set()
        for chunk_id in chunk_order[:k]:
            chunk = documents_map.get(chunk_id)
            if chunk:
                retrieved_sources.add((chunk.source_file, chunk.page_number))

        hits = 0
        for expected in expected_sources:
            if (expected.source_file, expected.page_number) in retrieved_sources:
                hits += 1

        return hits / len(expected_sources) if expected_sources else 1.0

    @staticmethod
    def precision_at_k(
        chunk_order: list,
        documents_map: dict,
        expected_sources: list[ExpectedSource],
        k: int = 5,
    ) -> float:
        """Compute Precision@K: fraction of top-K retrieved chunks that are relevant."""
        if not expected_sources or not chunk_order:
            return 1.0 if not expected_sources else 0.0

        expected_set = {(s.source_file, s.page_number) for s in expected_sources}
        top_k_chunks = chunk_order[:k]
        if not top_k_chunks:
            return 0.0

        relevant_retrieved = 0
        for chunk_id in top_k_chunks:
            chunk = documents_map.get(chunk_id)
            if chunk and (chunk.source_file, chunk.page_number) in expected_set:
                relevant_retrieved += 1

        return relevant_retrieved / len(top_k_chunks)

    @staticmethod
    def mrr(
        chunk_order: list,
        documents_map: dict,
        expected_sources: list[ExpectedSource],
    ) -> float:
        """Compute Mean Reciprocal Rank (MRR) for expected sources."""
        if not expected_sources or not chunk_order:
            return 1.0 if not expected_sources else 0.0

        expected_set = {(s.source_file, s.page_number) for s in expected_sources}
        for rank, chunk_id in enumerate(chunk_order, start=1):
            chunk = documents_map.get(chunk_id)
            if chunk and (chunk.source_file, chunk.page_number) in expected_set:
                return 1.0 / rank

        return 0.0

    @staticmethod
    def ndcg_at_k(
        chunk_order: list,
        documents_map: dict,
        expected_sources: list[ExpectedSource],
        k: int = 5,
    ) -> float:
        """Compute nDCG@K for retrieved chunks."""
        import math
        if not expected_sources or not chunk_order:
            return 1.0 if not expected_sources else 0.0

        expected_set = {(s.source_file, s.page_number) for s in expected_sources}
        top_k_chunks = chunk_order[:k]

        dcg = 0.0
        for i, chunk_id in enumerate(top_k_chunks, start=1):
            chunk = documents_map.get(chunk_id)
            rel = 1.0 if (chunk and (chunk.source_file, chunk.page_number) in expected_set) else 0.0
            dcg += rel / math.log2(i + 1)

        ideal_rels = [1.0] * min(len(expected_set), k)
        idcg = sum(rel / math.log2(i + 1) for i, rel in enumerate(ideal_rels, start=1))

        if idcg == 0.0:
            return 0.0

        return dcg / idcg

    @staticmethod
    def multi_source_covered(
        chunk_order: list,
        documents_map: dict,
        expected_sources: list[ExpectedSource],
        k: int = 5,
    ) -> float:
        """Fraction of unique expected sources found in top-K retrieved chunks."""
        if not expected_sources:
            return 1.0

        expected_set = {(s.source_file, s.page_number) for s in expected_sources}
        retrieved_set = set()
        for chunk_id in chunk_order[:k]:
            chunk = documents_map.get(chunk_id)
            if chunk:
                retrieved_set.add((chunk.source_file, chunk.page_number))

        covered = expected_set.intersection(retrieved_set)
        return len(covered) / len(expected_set)

    @staticmethod
    def abstention_correct(
        response: CitedResponse,
        eval_case: EvalCase,
    ) -> bool:
        """
        True if abstention status matches expectation.
        Also checks that abstaining responses have zero citations.
        """
        expected_abstain = eval_case.should_abstain
        actual_abstain = not response.is_supported

        if expected_abstain != actual_abstain:
            return False

        # If abstaining, must have no citations
        if actual_abstain and response.citations:
            return False

        # If not abstaining, should have citations
        if not actual_abstain and not response.citations and expected_abstain:
            return False

        return True

    @staticmethod
    def fact_coverage(
        response: CitedResponse,
        eval_case: EvalCase,
    ) -> float:
        """
        Fraction of expected_facts present in answer (case-insensitive, whitespace-normalized).
        """
        if not eval_case.expected_facts:
            return 1.0

        answer_lower = response.answer.lower().strip()
        # Normalize whitespace in answer
        answer_normalized = " ".join(answer_lower.split())

        hits = 0
        for fact in eval_case.expected_facts:
            fact_lower = fact.lower().strip()
            fact_normalized = " ".join(fact_lower.split())
            if fact_normalized in answer_normalized:
                hits += 1

        return hits / len(eval_case.expected_facts)

    @staticmethod
    def schema_valid(
        response: CitedResponse,
        tokens_used: Optional[TokenUsage] = None,
    ) -> bool:
        """
        Verifies response conforms to CitedResponse schema with valid fields.
        """
        try:
            # Check required fields exist and have correct types
            if not isinstance(response.answer, str):
                return False
            if len(response.answer) == 0:
                return False
            if not isinstance(response.is_supported, bool):
                return False
            if not isinstance(response.confidence_score, (int, float)):
                return False
            if not (0.0 <= response.confidence_score <= 1.0):
                return False

            # Check citations if supported
            if response.is_supported:
                if not isinstance(response.citations, list):
                    return False
                for citation in response.citations:
                    if not isinstance(citation.chunk_id, str):
                        return False
                    if not isinstance(citation.source_file, str):
                        return False
                    if not isinstance(citation.page_number, int):
                        return False
                    if not (citation.page_number >= 1):
                        return False

            # Check token usage if provided
            if tokens_used is not None:
                if not isinstance(tokens_used, TokenUsage):
                    return False
                if tokens_used.prompt_tokens < 0:
                    return False
                if tokens_used.completion_tokens < 0:
                    return False

            return True

        except Exception as e:
            logger.debug(f"Schema validation error: {e}")
            return False

    @classmethod
    def evaluate(
        cls,
        response: CitedResponse,
        documents_map: dict,  # chunk_id -> DocumentChunk
        chunk_order: list,  # Ordered list of chunk_ids
        eval_case: EvalCase,
        tokens_used: Optional[TokenUsage] = None,
    ) -> DeterministicMetrics:
        """
        Compute all deterministic metrics for a query.
        """
        return DeterministicMetrics(
            citation_precision=cls.citation_precision(response, documents_map),
            source_recall=cls.source_recall(response, documents_map, chunk_order, eval_case.expected_sources),
            precision_at_k=cls.precision_at_k(chunk_order, documents_map, eval_case.expected_sources),
            mrr=cls.mrr(chunk_order, documents_map, eval_case.expected_sources),
            ndcg_at_k=cls.ndcg_at_k(chunk_order, documents_map, eval_case.expected_sources),
            abstention_correct=cls.abstention_correct(response, eval_case),
            fact_coverage=cls.fact_coverage(response, eval_case),
            schema_valid=cls.schema_valid(response, tokens_used),
            multi_source_covered=cls.multi_source_covered(chunk_order, documents_map, eval_case.expected_sources),
        )


def compute_turkish_citations(answer: str) -> list[str]:
    """Helper to extract Turkish bracket citations from answer."""
    normalized = answer.replace("【", "[").replace("】", "]")
    return re.findall(r"\[chunk_(\d+)\]", normalized)


def compute_expected_sources_from_chunks(
    chunk_ids: list[str],
    chunks: list[DocumentChunk],
) -> list[ExpectedSource]:
    """Convert chunk IDs to ExpectedSource format."""
    chunk_map = {c.chunk_id: c for c in chunks}
    sources = []
    for chunk_id in chunk_ids:
        if chunk_id in chunk_map:
            chunk = chunk_map[chunk_id]
            sources.append(ExpectedSource(
                source_file=chunk.source_file,
                page_number=chunk.page_number,
            ))
    return sources