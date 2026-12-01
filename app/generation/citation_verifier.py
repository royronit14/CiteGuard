"""
Citation Verifier: Deterministic verification of LLM-generated citations.

Ensures cited chunks actually exist in retrieved context and flags hallucinations.
"""

import logging
import re
from typing import Optional

from app.schemas import Citation, CitedResponse, DocumentChunk

logger = logging.getLogger(__name__)


class CitationVerifier:
    """Deterministically verify citations against retrieved chunks."""

    @staticmethod
    def verify(response: CitedResponse, retrieved_chunks: list[DocumentChunk]) -> CitedResponse:
        """
        Verify citations and strip hallucinated ones.
        If no structured citations exist but answer contains [chunk_N] references,
        extract them from inline citations.

        Args:
            response: CitedResponse from LLM
            retrieved_chunks: Retrieved chunks used for generation

        Returns:
            CitedResponse with hallucinated citations removed/flagged
        """
        if not response.is_supported:
            # Unsupported responses should have no citations (enforced by schema)
            return response

        # Build lookup map
        chunk_map = {chunk.chunk_id: chunk for chunk in retrieved_chunks}

        # Verify each citation if any exist
        verified_citations = []
        hallucinated_count = 0

        for citation in response.citations:
            chunk = chunk_map.get(citation.chunk_id)

            if chunk is None:
                logger.warning(f"Hallucinated chunk_id: {citation.chunk_id}")
                hallucinated_count += 1
                continue

            # Verify source_file and page_number match
            if chunk.source_file != citation.source_file:
                logger.warning(
                    f"Citation source mismatch: expected {chunk.source_file}, "
                    f"got {citation.source_file}"
                )
                hallucinated_count += 1
                continue

            if chunk.page_number != citation.page_number:
                logger.warning(
                    f"Citation page mismatch for {chunk.chunk_id}: "
                    f"expected page {chunk.page_number}, got {citation.page_number}"
                )
                hallucinated_count += 1
                continue

            # Verify excerpt exists in chunk text
            if citation.excerpt not in chunk.text:
                logger.warning(
                    f"Citation excerpt not found in chunk {chunk.chunk_id}: "
                    f'"{citation.excerpt[:50]}"'
                )
                hallucinated_count += 1
                continue

            # Citation is valid
            verified_citations.append(citation)

        # If we have verified citations, use them
        if verified_citations:
            if hallucinated_count > 0:
                logger.warning(
                    f"Stripped {hallucinated_count} hallucinated citations, "
                    f"kept {len(verified_citations)}"
                )
            response.citations = verified_citations
            return response

        # No verified citations - try to extract from inline [chunk_N] or Unicode 【chunk_N】 references
        if response.answer:
            # Normalize Unicode brackets to ASCII for regex
            normalized_answer = response.answer.replace('【', '[').replace('】', ']')
            chunk_refs = re.findall(r'\[chunk_(\d+)\]', normalized_answer)
            if chunk_refs:
                logger.info(
                    f"No structured citations, but found {len(chunk_refs)} inline chunk references"
                )
                inline_citations = []
                for idx in chunk_refs:
                    chunk_num = int(idx)
                    if chunk_num < len(retrieved_chunks):
                        chunk = retrieved_chunks[chunk_num]
                        inline_citations.append(Citation(
                            chunk_id=chunk.chunk_id,
                            source_file=chunk.source_file,
                            page_number=chunk.page_number,
                            excerpt=chunk.text[:300],
                        ))
                if inline_citations:
                    logger.info(f"Extracted {len(inline_citations)} citations from inline references")
                    response.citations = inline_citations
                    return response

        # Response claimed to be supported but no valid citations exist
        logger.warning(
            "Response claimed to be supported but no valid citations remain. Forcing abstention."
        )
        response.is_supported = False
        response.citations = []
        response.abstention_reason = "Response contained only hallucinated citations."

        return response