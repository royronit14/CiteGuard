"""
Ingestion Service: Orchestrates PDF loading, chunking, and corpus management.

Handles batch ingestion with corpus-level hashing for cache invalidation.
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Optional

from app.config import get_settings
from app.schemas import DocumentChunk
from app.ingestion.pdf_loader import extract_pdf_text
from app.ingestion.chunker import chunk_documents

logger = logging.getLogger(__name__)


def compute_corpus_hash(pdf_paths: list[str | Path]) -> str:
    """
    Compute deterministic hash of entire corpus based on file content.

    Hash is based on: sorted filenames + complete file content (streamed).
    Independent of modification time, so it's reproducible across machines
    and git clones (critical for Stage 3 semantic cache invalidation).

    Args:
        pdf_paths: List of PDF file paths

    Returns:
        SHA256 hash string (hex)
    """
    hasher = hashlib.sha256()

    for pdf_path in sorted(pdf_paths):
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            continue

        # Include filename for path uniqueness
        hasher.update(pdf_path.name.encode())

        # Stream file content in chunks to avoid loading entire file into memory
        with open(pdf_path, "rb") as f:
            while True:
                chunk = f.read(8192)  # 8KB chunks
                if not chunk:
                    break
                hasher.update(chunk)

    return hasher.hexdigest()


def ingest_pdfs(
    pdf_paths: list[str | Path],
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> dict:
    """
    Ingest a batch of PDFs and return chunks with corpus hash.

    Args:
        pdf_paths: List of PDF file paths
        chunk_size: Override config chunk_size
        chunk_overlap: Override config chunk_overlap

    Returns:
        Dictionary with:
        - chunks: List of DocumentChunk objects
        - corpus_hash: SHA256 of full corpus
        - num_documents: Total PDFs ingested
        - total_chunks: Total chunks created
        - stats: Ingestion statistics

    Raises:
        ValueError: If no valid PDFs found
    """
    settings = get_settings()

    if chunk_size is None:
        chunk_size = settings.chunk_size
    if chunk_overlap is None:
        chunk_overlap = settings.chunk_overlap

    # Normalize paths and filter
    pdf_paths = [Path(p) for p in pdf_paths if Path(p).exists() and Path(p).suffix.lower() == ".pdf"]

    if not pdf_paths:
        raise ValueError("No valid PDF files found in provided paths")

    # Compute corpus hash BEFORE ingestion
    corpus_hash = compute_corpus_hash(pdf_paths)
    logger.info(f"Corpus hash: {corpus_hash}")

    all_chunks: list[DocumentChunk] = []
    stats = {"processed": 0, "failed": 0, "total_chars": 0, "total_chunks": 0}

    for pdf_path in pdf_paths:
        try:
            logger.info(f"Ingesting {pdf_path.name}...")

            # Extract text
            extracted = extract_pdf_text(pdf_path)

            # Chunk document
            chunks = chunk_documents(
                pages=extracted["pages"],
                source_file=extracted["filename"],
                doc_hash=corpus_hash,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

            all_chunks.extend(chunks)
            stats["processed"] += 1
            stats["total_chars"] += extracted["total_chars"]
            stats["total_chunks"] += len(chunks)

            logger.info(
                f"  ✓ {extracted['filename']}: {len(chunks)} chunks, "
                f"{extracted['total_chars']} chars"
            )

        except Exception as e:
            logger.error(f"Failed to ingest {pdf_path}: {e}")
            stats["failed"] += 1

    if not all_chunks:
        raise ValueError("No chunks generated from any PDF")

    logger.info(
        f"Ingestion complete: {stats['processed']} docs, "
        f"{stats['total_chunks']} chunks, {stats['total_chars']} chars"
    )

    return {
        "chunks": all_chunks,
        "corpus_hash": corpus_hash,
        "num_documents": stats["processed"],
        "total_chunks": len(all_chunks),
        "stats": stats,
    }
