"""
Document Chunker: Split extracted PDF text into overlapping chunks with provenance.

Preserves page boundaries and generates deterministic chunk IDs.
"""

import hashlib
import logging
from pathlib import Path
from typing import Optional

from app.schemas import DocumentChunk

logger = logging.getLogger(__name__)


def chunk_documents(
    pages: list[str],
    source_file: str,
    doc_hash: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """
    Split document pages into overlapping chunks while preserving page boundaries.

    Each chunk belongs to exactly one page (page boundaries are hard constraints).
    Chunks are created with deterministic IDs based on source, page, and position.

    Args:
        pages: List of page texts (1-indexed, so pages[0] = page 1)
        source_file: Original PDF filename
        doc_hash: Hash of full document set
        chunk_size: Target chunk size in characters
        chunk_overlap: Character overlap between consecutive chunks

    Returns:
        List of DocumentChunk objects with valid chunk_id, text, metadata

    Raises:
        ValueError: If chunk parameters are invalid
    """
    if chunk_size <= 0 or chunk_overlap < 0:
        raise ValueError(f"Invalid chunk params: size={chunk_size}, overlap={chunk_overlap}")

    if chunk_overlap >= chunk_size:
        raise ValueError(f"Chunk overlap ({chunk_overlap}) >= size ({chunk_size})")

    if not pages:
        raise ValueError("No pages to chunk")

    chunks: list[DocumentChunk] = []
    chunk_index = 0  # Global counter for all chunks

    for page_num, page_text in enumerate(pages, start=1):
        # Skip empty pages but maintain page numbering
        if not page_text or not page_text.strip():
            logger.debug(f"Skipping empty page {page_num} in {source_file}")
            continue

        # Create chunks within this page boundary
        page_chunks = _chunk_page(
            page_text=page_text,
            page_number=page_num,
            source_file=source_file,
            doc_hash=doc_hash,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for page_chunk in page_chunks:
            # Assign global chunk index (for deterministic ordering)
            page_chunk.chunk_id = _generate_chunk_id(
                source_file, page_num, chunk_index, doc_hash, page_chunk.text
            )
            chunks.append(page_chunk)
            chunk_index += 1

    if not chunks:
        logger.warning(f"No chunks generated from {source_file}")

    return chunks


def _chunk_page(
    page_text: str,
    page_number: int,
    source_file: str,
    doc_hash: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[DocumentChunk]:
    """
    Split a single page into overlapping chunks.

    Args:
        page_text: Text content of the page
        page_number: 1-indexed page number
        source_file: Original filename
        doc_hash: Document hash
        chunk_size: Target chunk size
        chunk_overlap: Overlap between chunks

    Returns:
        List of DocumentChunk (with chunk_id = placeholder, assigned by caller)
    """
    page_chunks = []
    page_text = page_text.strip()

    if not page_text:
        return page_chunks

    # If page fits in one chunk, return single chunk
    if len(page_text) <= chunk_size:
        chunk = DocumentChunk(
            chunk_id="placeholder",  # Will be assigned by caller
            source_file=source_file,
            page_number=page_number,
            text=page_text,
            doc_hash=doc_hash,
            score=None,
        )
        page_chunks.append(chunk)
        return page_chunks

    # Create overlapping chunks
    pos = 0
    while pos < len(page_text):
        # Calculate end position
        end_pos = min(pos + chunk_size, len(page_text))

        # If not at end, try to split at sentence boundary
        if end_pos < len(page_text):
            # Look back for period, question mark, exclamation
            last_sentence = max(
                page_text.rfind(".") + 1,
                page_text.rfind("?") + 1,
                page_text.rfind("!") + 1,
            )

            # Only use sentence boundary if it's within reasonable range
            if last_sentence > pos + chunk_size * 0.5:
                end_pos = last_sentence

        chunk_text = page_text[pos : end_pos].strip()

        if chunk_text:  # Only add non-empty chunks
            chunk = DocumentChunk(
                chunk_id="placeholder",  # Will be assigned by caller
                source_file=source_file,
                page_number=page_number,
                text=chunk_text,
                doc_hash=doc_hash,
                score=None,
            )
            page_chunks.append(chunk)

        # Move position forward (with overlap)
        pos = end_pos - chunk_overlap

        # Prevent infinite loop on very small page_text
        if end_pos == len(page_text):
            break

    return page_chunks


def _generate_chunk_id(
    source_file: str, page_number: int, chunk_index: int, doc_hash: str, chunk_text: str = ""
) -> str:
    """
    Generate deterministic chunk ID with per-chunk content hashing.

    Format: {source_base}_p{page}_c{index}_{content_hash_prefix}

    Args:
        source_file: Original filename (e.g., "acme_policy.pdf")
        page_number: 1-indexed page number
        chunk_index: Global chunk index (0, 1, 2, ...)
        doc_hash: Document set hash (used as fallback if chunk_text empty)
        chunk_text: Chunk text content (for content-based hashing)

    Returns:
        Deterministic chunk ID string
    """
    # Remove extension from source
    source_base = Path(source_file).stem

    # Content-based hash of chunk text (or corpus hash fallback)
    if chunk_text:
        content_hash = hashlib.sha256(chunk_text.encode()).hexdigest()[:8]
    else:
        content_hash = doc_hash[:8] if doc_hash else "unknown"

    chunk_id = f"{source_base}_p{page_number}_c{chunk_index}_{content_hash}"
    return chunk_id
