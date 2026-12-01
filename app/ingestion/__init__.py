"""Ingestion module: PDF loading, chunking, and corpus management."""

from app.ingestion.pdf_loader import extract_pdf_text, normalize_text
from app.ingestion.chunker import chunk_documents
from app.ingestion.service import ingest_pdfs, compute_corpus_hash

__all__ = [
    "extract_pdf_text",
    "normalize_text",
    "chunk_documents",
    "ingest_pdfs",
    "compute_corpus_hash",
]
