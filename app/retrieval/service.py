"""
Retrieval Service: High-level API for indexing and querying.

Orchestrates ingestion, index building, persistence, and retrieval.
"""

import logging
from pathlib import Path
from typing import Optional

from app.config import get_settings
from app.schemas import DocumentChunk
from app.ingestion.service import ingest_pdfs
from app.retrieval.hybrid import HybridRetriever

logger = logging.getLogger(__name__)


class RetrievalService:
    """High-level retrieval service."""

    def __init__(self, index_dir: Optional[str | Path] = None):
        """Initialize retrieval service with optional custom index directory."""
        settings = get_settings()
        self.index_dir = Path(index_dir) if index_dir else Path(settings.index_dir)
        self.retriever = HybridRetriever()
        self.corpus_hash = None
        self._is_loaded = False

    def ingest_and_index(
        self,
        pdf_paths: list[str | Path],
        save_index: bool = True,
    ) -> dict:
        """
        Ingest PDFs, build index, optionally save to disk.

        Args:
            pdf_paths: List of PDF file paths
            save_index: Whether to save index to disk

        Returns:
            Dictionary with ingestion and indexing results
        """
        logger.info(f"Ingesting {len(pdf_paths)} PDFs...")

        # Ingest
        ingestion_result = ingest_pdfs(pdf_paths)
        chunks = ingestion_result["chunks"]
        self.corpus_hash = ingestion_result["corpus_hash"]

        logger.info(f"Building index for {len(chunks)} chunks...")

        # Build index (sets corpus_hash on retriever)
        self.retriever.build_index(chunks)
        self.corpus_hash = self.retriever.corpus_hash
        self._is_loaded = True

        # Save index (includes corpus_hash in metadata)
        if save_index:
            self.index_dir.mkdir(parents=True, exist_ok=True)
            self.retriever.save(str(self.index_dir))
            logger.info(f"Index saved to {self.index_dir}")

        return {
            "success": True,
            "corpus_hash": self.corpus_hash,
            "total_chunks": len(chunks),
            "ingestion_stats": ingestion_result["stats"],
            "index_dir": str(self.index_dir) if save_index else None,
        }

    def load_index(self) -> None:
        """Load index from disk."""
        if not self.index_dir.exists():
            raise FileNotFoundError(f"Index directory not found: {self.index_dir}")

        logger.info(f"Loading index from {self.index_dir}...")
        self.retriever.load(str(self.index_dir))
        self._is_loaded = True
        logger.info("Index loaded successfully")

    def retrieve(
        self,
        query: str,
        mode: str = "hybrid_rerank",
        top_k: int = 5,
    ) -> list[tuple[DocumentChunk, float]]:
        """
        Retrieve chunks for a query.

        Args:
            query: Query text
            mode: "naive" (hybrid no rerank) or "hybrid_rerank" (with reranking)
            top_k: Number of results to return

        Returns:
            List of (DocumentChunk, score) tuples
        """
        if not self._is_loaded:
            raise ValueError("Index not loaded. Call load_index() or ingest_and_index() first.")

        settings = get_settings()

        if mode == "hybrid_rerank":
            use_reranker = True
            top_k_final = top_k
        elif mode == "naive":
            use_reranker = False
            top_k_final = top_k
        else:
            raise ValueError(f"Unknown mode: {mode}")

        logger.info(f"Retrieving (mode={mode}, top_k={top_k})...")

        results = self.retriever.search(
            query=query,
            top_k_dense=settings.top_k_dense,
            top_k_sparse=settings.top_k_sparse,
            top_k_final=top_k_final,
            use_reranker=use_reranker,
        )

        return results

    def is_ready(self) -> bool:
        """Check if service is ready to retrieve."""
        return self._is_loaded
