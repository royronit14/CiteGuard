"""
Hybrid Retriever: Reciprocal Rank Fusion (RRF) combining dense + sparse search.

Merges FAISS and BM25 results, deduplicates by chunk_id, and applies optional reranking.
"""

import json
import logging
import os
import shutil
import uuid
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.config import get_settings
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
        self._reranker = None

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

        # Reranking (optional; disabled globally when ENABLE_RERANKER=false)
        if use_reranker and get_settings().enable_reranker:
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
        expected_errors: tuple[type[BaseException], ...] = (
            ImportError,
            TypeError,
            AttributeError,
            OSError,
            RuntimeError,
        )
        try:
            import onnxruntime.capi.onnxruntime_pybind11_state as ort_state
            if hasattr(ort_state, "Fail"):
                expected_errors = expected_errors + (ort_state.Fail,)
        except Exception:
            pass

        try:
            from flashrank import Ranker, RerankRequest

            # Initialize ranker once and reuse across queries
            if self._reranker is None:
                self._reranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")
            ranker = self._reranker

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

        except expected_errors as e:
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
        """
        Save both dense and sparse indexes using generation-based atomic persistence.
        """
        index_dir_path = Path(index_dir)
        index_dir_path.mkdir(parents=True, exist_ok=True)
        gens_dir = index_dir_path / "generations"
        gens_dir.mkdir(parents=True, exist_ok=True)

        # 1. Create staging generation directory
        staging_id = f"staging_{uuid.uuid4().hex[:8]}"
        staging_dir = gens_dir / staging_id
        staging_dir.mkdir(parents=True, exist_ok=True)

        try:
            # 2. Save artifacts into staging
            if hasattr(self, "corpus_hash") and self.corpus_hash:
                self.dense.corpus_hash = self.corpus_hash
            self.dense.save(staging_dir)
            self.sparse.save(staging_dir)

            # 3. Validate cross-artifact consistency
            dense_index_path = staging_dir / "dense.index"
            dense_meta_path = staging_dir / "dense_metadata.json"
            sparse_corpus_path = staging_dir / "sparse_corpus.json"

            if not (dense_index_path.exists() and dense_meta_path.exists() and sparse_corpus_path.exists()):
                raise ValueError("Missing one or more required index persistence artifacts.")

            with open(dense_meta_path, "r", encoding="utf-8") as f:
                dense_meta = json.load(f)
            with open(sparse_corpus_path, "r", encoding="utf-8") as f:
                sparse_data = json.load(f)

            chunk_ids_dense = dense_meta.get("chunk_ids", [])
            chunk_ids_sparse = sparse_data.get("chunk_ids", [])
            vector_dim = dense_meta.get("embedding_dim")
            corpus_hash = dense_meta.get("corpus_hash") or getattr(self, "corpus_hash", "unknown")

            if len(chunk_ids_dense) != len(chunk_ids_sparse) or chunk_ids_dense != chunk_ids_sparse:
                raise ValueError("Cross-artifact inconsistency: dense chunk_ids do not match sparse chunk_ids.")

            # 4. Compute SHA-256 checksums
            checksums = {}
            for path in [dense_index_path, dense_meta_path, sparse_corpus_path]:
                sha = hashlib.sha256()
                with open(path, "rb") as pf:
                    while chunk := pf.read(8192):
                        sha.update(chunk)
                checksums[path.name] = sha.hexdigest()

            # 5. Create Manifest
            gen_id = f"gen_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
            manifest = {
                "manifest_version": "1.0",
                "generation_id": gen_id,
                "corpus_hash": corpus_hash,
                "vector_count": len(chunk_ids_dense),
                "vector_dim": vector_dim,
                "chunk_count": len(chunk_ids_dense),
                "artifacts": checksums,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            manifest_path = staging_dir / "manifest.json"
            with open(manifest_path, "w", encoding="utf-8") as mf:
                json.dump(manifest, mf, indent=2)

            # 6. Promote staging to immutable generation directory
            final_gen_dir = gens_dir / gen_id
            if final_gen_dir.exists():
                shutil.rmtree(final_gen_dir)
            staging_dir.rename(final_gen_dir)

            # 7. Atomic Pointer Commit Protocol
            current_pointer = index_dir_path / "CURRENT"
            previous_pointer = index_dir_path / "PREVIOUS"

            old_gen_id = None
            if current_pointer.exists():
                try:
                    old_gen_id = current_pointer.read_text(encoding="utf-8").strip()
                except Exception:
                    pass

            if old_gen_id:
                prev_tmp = index_dir_path / "PREVIOUS.tmp"
                with open(prev_tmp, "wb") as pf:
                    pf.write(old_gen_id.encode("utf-8"))
                    pf.flush()
                    os.fsync(pf.fileno())
                if previous_pointer.exists():
                    try:
                        os.remove(previous_pointer)
                    except Exception:
                        pass
                os.replace(prev_tmp, previous_pointer)

            curr_tmp = index_dir_path / "CURRENT.tmp"
            with open(curr_tmp, "wb") as cf:
                cf.write(gen_id.encode("utf-8"))
                cf.flush()
                os.fsync(cf.fileno())
            if current_pointer.exists():
                try:
                    os.remove(current_pointer)
                except Exception:
                    pass
            os.replace(curr_tmp, current_pointer)

            logger.info(f"Committed generation {gen_id} successfully.")

        except Exception as e:
            logger.error(f"Failed to save generation index: {e}")
            if staging_dir.exists():
                try:
                    shutil.rmtree(staging_dir)
                except Exception:
                    pass
            raise

    def load(self, index_dir: str) -> None:
        """
        Load index from disk with generation support, pointer recovery, and legacy compatibility.
        """
        index_dir_path = Path(index_dir)
        current_pointer = index_dir_path / "CURRENT"
        previous_pointer = index_dir_path / "PREVIOUS"
        gens_dir = index_dir_path / "generations"

        target_gen_dir = None

        # 1. Try loading via CURRENT pointer
        if current_pointer.exists():
            try:
                gen_id = current_pointer.read_text(encoding="utf-8").strip()
                gen_dir = gens_dir / gen_id
                if gen_dir.exists() and (gen_dir / "manifest.json").exists():
                    target_gen_dir = gen_dir
            except Exception as e:
                logger.warning(f"Failed to read CURRENT pointer: {e}")

        # 2. If CURRENT failed, try PREVIOUS pointer
        if target_gen_dir is None and previous_pointer.exists():
            try:
                prev_id = previous_pointer.read_text(encoding="utf-8").strip()
                prev_dir = gens_dir / prev_id
                if prev_dir.exists() and (prev_dir / "manifest.json").exists():
                    logger.warning(f"CURRENT pointer invalid/missing. Recovering via PREVIOUS ({prev_id}).")
                    target_gen_dir = prev_dir
                    current_pointer.write_text(prev_id, encoding="utf-8")
            except Exception as e:
                logger.warning(f"Failed to recover via PREVIOUS pointer: {e}")

        # 3. If no valid generation found, check legacy flat layout
        if target_gen_dir is None:
            legacy_dense = index_dir_path / "dense.index"
            legacy_sparse = index_dir_path / "sparse_corpus.json"
            if legacy_dense.exists() and legacy_sparse.exists():
                logger.info("Found legacy flat index layout. Performing idempotent migration...")
                self.dense.load(index_dir_path)
                self.sparse.load(index_dir_path)
                self.chunks_map = self.sparse.chunks_map
                dense_meta_path = index_dir_path / "dense_metadata.json"
                if dense_meta_path.exists():
                    with open(dense_meta_path, encoding="utf-8") as f:
                        meta = json.load(f)
                        self.corpus_hash = meta.get("corpus_hash")
                if not self.corpus_hash and self.chunks_map:
                    first_chunk = next(iter(self.chunks_map.values()), None)
                    if first_chunk and hasattr(first_chunk, "doc_hash"):
                        self.corpus_hash = first_chunk.doc_hash
                self.save(index_dir)
                return
            else:
                raise FileNotFoundError(f"No valid generation or index found in {index_dir_path}")

        # 4. Load from target generation directory with artifact validation
        manifest_path = target_gen_dir / "manifest.json"
        with open(manifest_path, "r", encoding="utf-8") as mf:
            manifest = json.load(mf)

        for artifact_name, expected_hash in manifest.get("artifacts", {}).items():
            artifact_path = target_gen_dir / artifact_name
            if not artifact_path.exists():
                raise FileNotFoundError(f"Missing generation artifact: {artifact_name}")
            sha = hashlib.sha256()
            with open(artifact_path, "rb") as pf:
                while chunk := pf.read(8192):
                    sha.update(chunk)
            if sha.hexdigest() != expected_hash:
                raise ValueError(f"Checksum mismatch for generation artifact: {artifact_name}")

        self.dense.load(target_gen_dir)
        self.sparse.load(target_gen_dir)
        self.chunks_map = self.sparse.chunks_map

        dense_meta_path = target_gen_dir / "dense_metadata.json"
        if dense_meta_path.exists():
            with open(dense_meta_path, encoding="utf-8") as f:
                meta = json.load(f)
                self.corpus_hash = meta.get("corpus_hash")

        if not self.corpus_hash and self.chunks_map:
            first_chunk = next(iter(self.chunks_map.values()), None)
            if first_chunk and hasattr(first_chunk, "doc_hash"):
                self.corpus_hash = first_chunk.doc_hash

        logger.info(f"Hybrid index loaded successfully from generation directory: {target_gen_dir}")
