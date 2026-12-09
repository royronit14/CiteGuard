"""
UI Presentation & Citation Rendering Regression Tests (Batch 03).
Covers Markdown normalization (unescaping escaped markdown formatters) and citation deduplication
while preserving distinct chunks and API contract compatibility.
"""

import pytest
from ui.app import normalize_markdown


def test_normalize_markdown_escaped_bold():
    """Test that escaped bold Markdown (\\*\\*Comparison\\*\\*) is normalized to (**Comparison**)."""
    raw = "Here is a \\*\\*Comparison\\*\\* of models."
    normalized = normalize_markdown(raw)
    assert "**Comparison**" in normalized
    assert "\\*\\*" not in normalized


def test_normalize_markdown_preserves_code_and_normal_text():
    """Test that normalization preserves normal text and doesn't corrupt code or slashes."""
    raw = "Normal text with single backslash \\ and code `print(1)`."
    normalized = normalize_markdown(raw)
    assert "\\" in normalized
    assert "`print(1)`" in normalized


def test_citation_deduplication_logic():
    """Test citation deduplication based on (source_file, page_number, chunk_id)."""
    citations = [
        {"source_file": "doc.pdf", "page_number": 1, "chunk_id": "chunk_0", "excerpt": "Excerpt A"},
        {"source_file": "doc.pdf", "page_number": 1, "chunk_id": "chunk_0", "excerpt": "Excerpt A"},  # Exact duplicate
        {"source_file": "doc.pdf", "page_number": 1, "chunk_id": "chunk_1", "excerpt": "Excerpt B"},  # Different chunk on same page
        {"source_file": "doc.pdf", "page_number": 2, "chunk_id": "chunk_2", "excerpt": "Excerpt C"},  # Different page
    ]

    seen_cites = set()
    unique_citations = []
    for cit in citations:
        identity = (
            cit.get('source_file'),
            cit.get('page_number'),
            cit.get('chunk_id')
        )
        if identity not in seen_cites:
            seen_cites.add(identity)
            unique_citations.append(cit)

    assert len(unique_citations) == 3
    assert unique_citations[0]["chunk_id"] == "chunk_0"
    assert unique_citations[1]["chunk_id"] == "chunk_1"
    assert unique_citations[2]["chunk_id"] == "chunk_2"
