
"""
Semantic Cache: FAISS + SQLite persistent cache with corpus-scoped invalidation.

Stores query embeddings in FAISS and cached responses in SQLite.
Retrieves cached answers for semantically equivalent queries.
"""

import json
import logging
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from fastembed import TextEmbedding

from app.config import get_data_root, get_settings
from app.schemas import CitedResponse

logger = logging.getLogger(__name__)


class SemanticCache:
    """Semantic cache using FAISS for query similarity + SQLite for persistence."""

    def __init__(self, cache_dir: Optional[str] = None, embedding_model: Optional[str] = None, db_path: Optional[str | Path] = None):
        """
        Initialize semantic cache.

        Args:
            cache_dir: Directory for cache database (defaults to data_root/cache)
            embedding_model: FastEmbed model (default from config)
            db_path: Explicit database file path
        """
        self.cache_dir = Path(cache_dir) if cache_dir else (get_data_root() / "cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        settings = get_settings()
        self.embedding_model = embedding_model or settings.embedding_model
        self.cache_similarity_threshold = settings.semantic_cache_threshold

        logger.info(f"Initializing FastEmbed for SemanticCache: {self.embedding_model}")
        self.embedder = TextEmbedding(model=self.embedding_model)

        self.faiss_index = None
        self.query_embeddings = []

        if db_path:
            self.db_path = Path(db_path)
        else:
            self.db_path = self.cache_dir / "semantic_cache.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._rebuild_faiss_index()

    def _init_db(self) -> None:
        """Initialize SQLite database schema."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache_entries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_text TEXT NOT NULL,
                    corpus_hash TEXT NOT NULL,
                    retrieval_mode TEXT NOT NULL CHECK(retrieval_mode IN ('naive', 'hybrid_rerank')),
                    response_json TEXT NOT NULL,
                    embedding_blob BLOB NOT NULL,
                    hit_count INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_accessed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(query_text, corpus_hash, retrieval_mode)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_corpus_hash_mode
                ON cache_entries(corpus_hash, retrieval_mode)
                """
            )
            conn.commit()

    def _rebuild_faiss_index(self) -> None:
        """Rebuild FAISS index from SQLite entries."""
        logger.info("Rebuilding FAISS index from cache...")

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT id, embedding_blob FROM cache_entries")
            rows = cursor.fetchall()

        if not rows:
            # Empty index
            self.faiss_index = None
            self.query_embeddings = []
            logger.info("Cache is empty")
            return

        # Reconstruct embeddings
        embeddings_list = []
        query_ids = []

        for entry_id, embedding_blob in rows:
            embedding = np.frombuffer(embedding_blob, dtype=np.float32)
            embeddings_list.append(embedding)
            query_ids.append(entry_id)

        # Build FAISS index
        embeddings = np.array(embeddings_list, dtype=np.float32)
        faiss.normalize_L2(embeddings)

        embedding_dim = embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(embedding_dim)
        self.faiss_index.add(embeddings)
        self.query_embeddings = query_ids

        logger.info(f"FAISS index rebuilt: {len(query_ids)} entries, dim={embedding_dim}")

    def lookup(
        self, query: str, corpus_hash: str, retrieval_mode: str
    ) -> tuple[Optional[CitedResponse], float, float]:
        """
        Look up query in cache with improved multi-candidate search.

        Searches top-k candidates in FAISS before filtering by corpus_hash/mode
        to avoid false misses when same query cached under different modes.

        Args:
            query: Query text
            corpus_hash: Corpus hash for scoping
            retrieval_mode: "naive" or "hybrid_rerank"

        Returns:
            (cached_response or None, similarity_score, lookup_ms)
        """
        start_time = time.perf_counter()

        if self.faiss_index is None or len(self.query_embeddings) == 0:
            lookup_ms = max(0.01, (time.perf_counter() - start_time) * 1000)
            return None, 0.0, lookup_ms

        # Embed query
        query_embedding = np.array(
            list(self.embedder.embed([query]))[0], dtype=np.float32
        ).reshape(1, -1)
        faiss.normalize_L2(query_embedding)

        # Search top-20 candidates (not just k=1) to find best match by mode/corpus
        top_k = min(20, self.faiss_index.ntotal)
        distances, indices = self.faiss_index.search(query_embedding, k=top_k)

        # Find best candidate matching corpus_hash AND retrieval_mode
        best_match = None
        best_similarity = 0.0
        best_entry_id = None

        for i, idx in enumerate(indices[0]):
            if idx < 0:
                continue

            similarity = float(distances[0][i])

            if similarity < self.cache_similarity_threshold:
                continue

            matched_entry_id = self.query_embeddings[idx]

            # Fetch from SQLite with corpus_hash and mode check
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute(
                    """
                    SELECT response_json, hit_count
                    FROM cache_entries
                    WHERE id = ? AND corpus_hash = ? AND retrieval_mode = ?
                    """,
                    (matched_entry_id, corpus_hash, retrieval_mode),
                )
                row = cursor.fetchone()

            if row is not None:
                # Found matching entry
                best_match = row
                best_similarity = similarity
                best_entry_id = matched_entry_id
                break

        # Log miss info when similarity is below threshold
        if best_match is None:
            lookup_ms = max(0.01, (time.perf_counter() - start_time) * 1000)
            logger.info(
                f"Cache miss (best_sim={best_similarity:.4f} < threshold={self.cache_similarity_threshold:.2f})"
            )
            return None, best_similarity, lookup_ms

        response_json, hit_count = best_match

        # Update hit count and last accessed
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                UPDATE cache_entries
                SET hit_count = hit_count + 1, last_accessed_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (best_entry_id,),
            )
            conn.commit()

        # Deserialize response
        response_data = json.loads(response_json)
        cached_response = CitedResponse(**response_data)

        lookup_ms = max(0.01, (time.perf_counter() - start_time) * 1000)
        logger.info(
            f"Cache hit: similarity={best_similarity:.4f} >= threshold={self.cache_similarity_threshold:.2f}, mode={retrieval_mode}, "
            f"hit_count={hit_count + 1}, lookup_ms={lookup_ms:.2f}"
        )

        return cached_response, best_similarity, lookup_ms

    def store(
        self, query: str, corpus_hash: str, retrieval_mode: str, response: CitedResponse
    ) -> None:
        """
        Store response in cache.

        Args:
            query: Query text
            corpus_hash: Corpus hash for scoping
            retrieval_mode: "naive" or "hybrid_rerank"
            response: CitedResponse to cache
        """
        # Only cache supported responses (don't cache errors/abstractions for now)
        if not response.is_supported:
            logger.debug("Skipping cache store for unsupported response")
            return

        # Embed query
        query_embedding = np.array(
            list(self.embedder.embed([query]))[0], dtype=np.float32
        )
        faiss.normalize_L2(query_embedding.reshape(1, -1))

        embedding_blob = query_embedding.astype(np.float32).tobytes()
        response_json = response.model_dump_json()

        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO cache_entries
                    (query_text, corpus_hash, retrieval_mode, response_json, embedding_blob, hit_count)
                    VALUES (?, ?, ?, ?, ?, 0)
                    """,
                    (query, corpus_hash, retrieval_mode, response_json, embedding_blob),
                )
                conn.commit()

            logger.info(f"Cached response for query: {query[:50]}...")

            # Rebuild FAISS to include new entry
            self._rebuild_faiss_index()

        except sqlite3.IntegrityError:
            logger.debug(f"Query already in cache (UNIQUE constraint)")

    def invalidate_corpus(self, corpus_hash: str) -> None:
        """
        Invalidate all cache entries for a corpus.

        Args:
            corpus_hash: Corpus hash to invalidate
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "DELETE FROM cache_entries WHERE corpus_hash = ?",
                (corpus_hash,),
            )
            deleted = cursor.rowcount
            conn.commit()

        logger.info(f"Invalidated {deleted} cache entries for corpus: {corpus_hash[:16]}...")

        # Rebuild FAISS
        self._rebuild_faiss_index()

    def clear(self) -> None:
        """Clear entire cache."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM cache_entries")
            conn.commit()

        self.faiss_index = None
        self.query_embeddings = []
        logger.info("Cache cleared")

    def close(self) -> None:
        """Close database connection and release resources."""
        # Note: We don't keep a persistent connection, but this can be called
        # to ensure any pending writes are committed
        try:
            if self.faiss_index is not None:
                del self.faiss_index
                self.faiss_index = None
        except Exception as e:
            logger.debug(f"Error during close: {e}")

    def stats(self) -> dict:
        """Get cache statistics."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                """
                SELECT
                    COUNT(*) as total_entries,
                    SUM(hit_count) as total_hits,
                    AVG(hit_count) as avg_hits_per_entry
                FROM cache_entries
                """
            )
            total, total_hits, avg_hits = cursor.fetchone()

        return {
            "total_entries": total or 0,
            "total_hits": total_hits or 0,
            "avg_hits_per_entry": avg_hits or 0.0,
            "cache_path": str(self.db_path),
        }
