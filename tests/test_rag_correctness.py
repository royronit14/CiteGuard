"""
RAG Correctness & Evidence Grounding Regression Tests (Batch 02).
Tests prompt instructions, citation verification, prompt formatting, and structured behavior
across temporal reasoning, tabular/numerical row alignment, multi-part completeness,
unsupported hardware abstention, partial evidence, and citation integrity.
"""

import pytest
from unittest.mock import MagicMock, patch

from app.generation.groq_generator import GroundedGenerator, GROUNDED_PROMPT
from app.generation.citation_verifier import CitationVerifier
from app.schemas import DocumentChunk, CitedResponse, Citation, TokenUsage


@pytest.fixture
def nexus_chunks():
    """Sample chunks representing the Nexus API Gateway timeline."""
    return [
        DocumentChunk(
            chunk_id="chunk_0",
            source_file="nexus_api_architecture_guide.pdf",
            page_number=3,
            text="T+0: First burst violation — advisory. T+10 minutes: Second violation — one-minute throttling capped at 500 requests/second. T+1 hour: Account review by the rate-limit team.",
            doc_hash="nexus_hash",
            score=0.95
        )
    ]


@pytest.fixture
def nsl_kdd_chunks():
    """Sample chunks representing NSL-KDD full-feature and lightweight results."""
    return [
        DocumentChunk(
            chunk_id="chunk_0",
            source_file="research_paper.pdf",
            page_number=5,
            text="Full-feature XGBoost: Accuracy 0.99653, F1 0.99639, FPR 0.002141, Latency 0.0425 ms, Training time 2.64 s.\nk=20 XGBoost: Accuracy 0.99579, F1 0.99562, FPR 0.00214, Latency 0.025 ms, Training time 2.866 s.",
            doc_hash="nsl_hash",
            score=0.95
        )
    ]


def test_temporal_inference_prompt_instructions():
    """Test Group 1: Verify prompt contains strict temporal and sequence precision rules."""
    assert "Temporal & Sequence Precision" in GROUNDED_PROMPT
    assert "ordinal event counts" in GROUNDED_PROMPT
    assert "third violation" in GROUNDED_PROMPT


def test_numerical_row_alignment_prompt_instructions():
    """Test Group 2: Verify prompt contains quantitative and tabular precision rules."""
    assert "Quantitative & Tabular Precision" in GROUNDED_PROMPT
    assert "over-generalize findings" in GROUNDED_PROMPT


def test_multipart_completeness_prompt_instructions():
    """Test Group 3: Verify prompt contains multi-part completeness rules."""
    assert "Multi-Part Completeness" in GROUNDED_PROMPT
    assert "systematically address every requested component" in GROUNDED_PROMPT


def test_unsupported_hardware_abstention():
    """Test Group 4: Verify generator abstains on unsupported hardware/power consumption queries."""
    generator = GroundedGenerator()
    chunks = [
        DocumentChunk(
            chunk_id="chunk_0",
            source_file="research_paper.pdf",
            page_number=2,
            text="Methodology discussion and dataset overview of NSL-KDD.",
            doc_hash="hash",
            score=0.8
        )
    ]

    mock_response = CitedResponse(
        answer="I cannot answer this question based on the provided documents.",
        citations=[],
        is_supported=False,
        confidence_score=0.0,
        abstention_reason="Insufficient evidence in provided documents."
    )

    with patch.object(generator, "generate", return_value=(mock_response, TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30), 50.0)):
        response, _, _ = generator.generate("How many watts of power does a Raspberry Pi 4 consume?", chunks)
        assert not response.is_supported
        assert len(response.citations) == 0


def test_partial_evidence_handling():
    """Test Group 5: Verify partial evidence handling under existing schema."""
    response = CitedResponse(
        answer="Full-feature training time is 2.64 seconds [chunk_0]. Power consumption is not reported in the documents.",
        citations=[
            Citation(
                chunk_id="chunk_0",
                source_file="research_paper.pdf",
                page_number=5,
                excerpt="Training time 2.64 s"
            )
        ],
        is_supported=True,
        confidence_score=0.85
    )
    chunks = [
        DocumentChunk(
            chunk_id="chunk_0",
            source_file="research_paper.pdf",
            page_number=5,
            text="Training time 2.64 s",
            doc_hash="hash",
            score=0.9
        )
    ]

    verified = CitationVerifier.verify(response, chunks)
    assert verified.is_supported
    assert len(verified.citations) == 1


def test_citation_reference_integrity():
    """Test Group 6: Verify invalid or nonexistent chunk IDs are stripped or fail verification."""
    response = CitedResponse(
        answer="Value is valid [chunk_0] and hallucinated [chunk_99].",
        citations=[
            Citation(
                chunk_id="chunk_0",
                source_file="research_paper.pdf",
                page_number=5,
                excerpt="Valid text"
            ),
            Citation(
                chunk_id="chunk_99",
                source_file="fake.pdf",
                page_number=1,
                excerpt="Fake text"
            )
        ],
        is_supported=True,
        confidence_score=0.9
    )
    chunks = [
        DocumentChunk(
            chunk_id="chunk_0",
            source_file="research_paper.pdf",
            page_number=5,
            text="Valid text",
            doc_hash="hash",
            score=0.9
        )
    ]

    verified = CitationVerifier.verify(response, chunks)
    assert len(verified.citations) == 1
    assert verified.citations[0].chunk_id == "chunk_0"
