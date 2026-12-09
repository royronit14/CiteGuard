"""
Hybrid Retriever: Reciprocal Rank Fusion (RRF) combining dense + sparse search.

Merges FAISS and BM25 results, deduplicates by chunk_id, and applies optional reranking.
"""

import json
import logging
from pathlib import Path
from typing import Optional

from app.schemas import DocumentChunk
from app.retrieval.dense import DenseRetriever
from app.retrieval.sparse import SparseRetriever

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Hybrid retriever combining dense (FAISS) + sparse (BM25) via RRF."""

    def __init__(self, rrf_k: int = 60, dense_weight: float = 1.0, sparse_weight: float = 1.0):
        """
        Initialize hybrid retriever.

        Args:
            rrf_k: Reciprocal rank fusion parameter (default 60)
            dense_weight: Weight for dense results
            sparse_weight: Weight for sparse results
        """
        self.dense = DenseRetriever()
        self.sparse = SparseRetriever()
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

        # Store chunks for scoring
        self.chunks_map = {}

    def build_index(self, chunks: list[DocumentChunk]) -> None:
        """
        Build both dense and sparse indexes.

        Args:
            chunks: List of DocumentChunk objects
        """
        logger.info("Building hybrid index (dense + sparse)...")
        self.dense.build_index(chunks)
        self.sparse.build_index(chunks)
        self.chunks_map = {chunk.chunk_id: chunk for chunk in chunks}

        # Extract corpus_hash from first chunk if available
        if chunks and hasattr(chunks[0], "doc_hash"):
            self.corpus_hash = chunks[0].doc_hash
        else:
            self.corpus_hash = None

        logger.info("Hybrid index built successfully")

    def search(
        self,
        query: str,
        top_k_dense: int = 10,
        top_k_sparse: int = 10,
        top_k_final: int = 5,
        use_reranker: bool = True,
    ) -> list[tuple[DocumentChunk, float]]:
        """
        Hybrid search with RRF fusion and optional reranking.

        Args:
            query: Query text
            top_k_dense: Dense search results to consider
            top_k_sparse: Sparse search results to consider
            top_k_final: Final results after reranking (if enabled)
            use_reranker: Whether to apply FlashRank reranking

        Returns:
            List of (DocumentChunk, final_score) tuples
        """
        logger.info(f"Hybrid search: query='{query[:50]}...', top_k_dense={top_k_dense}, top_k_sparse={top_k_sparse}")

        # Dense search
        dense_results = self.dense.search(query, top_k=top_k_dense)
        logger.debug(f"Dense results: {len(dense_results)} candidates")

        # Sparse search
        sparse_results = self.sparse.search(query, top_k=top_k_sparse)
        logger.debug(f"Sparse results: {len(sparse_results)} candidates")

        # RRF fusion
        fused_results = self._reciprocal_rank_fusion(dense_results, sparse_results)
        logger.debug(f"After RRF: {len(fused_results)} unique candidates")

        # Reranking (optional)
        if use_reranker:
            reranked = self._rerank(query, fused_results, top_k_final)
            logger.debug(f"After reranking: {len(reranked)} final results")
            return reranked
        else:
            # Return top-k by RRF score
            top_results = fused_results[:top_k_final]
            return [
                (self.chunks_map[chunk_id], score)
                for chunk_id, score in top_results
                if chunk_id in self.chunks_map
            ]

    def _reciprocal_rank_fusion(
        self, dense_results: list[tuple[str, float]], sparse_results: list[tuple[str, float]]
    ) -> list[tuple[str, float]]:
        """
        Fuse dense and sparse results using Reciprocal Rank Fusion (RRF).

        RRF score: sum of 1/(k + rank) across both rankings, weighted.

        Args:
            dense_results: [(chunk_id, dense_score), ...]
            sparse_results: [(chunk_id, sparse_score), ...]

        Returns:
            Sorted list of (chunk_id, fused_score) tuples
        """
        rrf_scores = {}

        # Dense results
        for rank, (chunk_id, score) in enumerate(dense_results):
            rrf_contribution = self.dense_weight / (self.rrf_k + rank + 1)
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + rrf_contribution

        # Sparse results
        for rank, (chunk_id, score) in enumerate(sparse_results):
            rrf_contribution = self.sparse_weight / (self.rrf_k + rank + 1)
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + rrf_contribution

        # Sort by RRF score descending
        sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        logger.debug(f"RRF fused {len(sorted_results)} unique chunks")
        return sorted_results

    def _rerank(
        self, query: str, candidates: list[tuple[str, float]], top_k: int = 5
    ) -> list[tuple[DocumentChunk, float]]:
        """
        Rerank candidates using FlashRank cross-encoder.

        Args:
            query: Query text
            candidates: [(chunk_id, rrf_score), ...]
            top_k: Number of final results

        Returns:
            List of (DocumentChunk, reranker_score) tuples
        """
        try:
            from flashrank import Ranker, RerankRequest

            # Initialize ranker (lazy import)
            ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")

            # Prepare passages - pass full chunk text for accurate reranking
            passages = [
                {
                    "id": chunk_id,
                    "title": "",
                    "text": self.chunks_map[chunk_id].text,
                }
                for chunk_id, _ in candidates
                if chunk_id in self.chunks_map
            ]

            if not passages:
                logger.warning("No valid passages for reranking")
                return []

            # Rerank using RerankRequest
            request = RerankRequest(query=query, passages=passages)
            reranked = ranker.rerank(request)

            # Extract top-k results
            results = []
            for item in reranked[:top_k]:
                chunk_id = item["id"]
                score = item["score"]
                if chunk_id in self.chunks_map:
                    results.append((self.chunks_map[chunk_id], float(score)))

            logger.info(f"FlashRank reranking successful: {len(results)} results with cross-encoder scores")
            return results

        except (ImportError, TypeError, AttributeError) as e:
            logger.error(
                f"FlashRank reranking failed ({type(e).__name__}: {e}). "
                f"Falling back to RRF scores (not cross-encoder)!"
            )
            # Fallback: return top-k by RRF score
            return [
                (self.chunks_map[chunk_id], score)
                for chunk_id, score in candidates[:top_k]
                if chunk_id in self.chunks_map
            ]

    def save(self, index_dir: str) -> None:
        """Save both dense and sparse indexes."""
        # Save corpus_hash with dense metadata
        if hasattr(self, "corpus_hash") and self.corpus_hash:
            self.dense.corpus_hash = self.corpus_hash
        self.dense.save(index_dir)
        self.sparse.save(index_dir)
        logger.info(f"Hybrid index saved to {index_dir}")

    def load(self, index_dir: str) -> None:
        """Load both dense and sparse indexes."""
        self.dense.load(index_dir)
        self.sparse.load(index_dir)
        # Rebuild chunks_map from sparse (which loads full chunks)
        self.chunks_map = self.sparse.chunks_map

        # Restore corpus_hash from dense metadata
        dense_meta_path = Path(index_dir) / "dense_metadata.json"
        if dense_meta_path.exists():
            with open(dense_meta_path, encoding="utf-8") as f:
                meta = json.load(f)
                self.corpus_hash = meta.get("corpus_hash")

            # If corpus_hash not in metadata, derive from first chunk
            if not self.corpus_hash and self.chunks_map:
                first_chunk = next(iter(self.chunks_map.values()), None)
                if first_chunk and hasattr(first_chunk, "doc_hash"):
                    self.corpus_hash = first_chunk.doc_hash

        logger.info(f"Hybrid index loaded from {index_dir}")
