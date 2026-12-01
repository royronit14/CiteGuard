"""
Sparse Retriever: BM25-based keyword search with JSON persistence.

Uses rank_bm25 for exact term matching, persisted as JSON (never pickle).
"""

import json
import logging
from pathlib import Path
from typing import Optional

from rank_bm25 import BM25Okapi

from app.schemas import DocumentChunk

logger = logging.getLogger(__name__)


class SparseRetriever:
    """BM25-based sparse vector retrieval."""

    def __init__(self):
        """Initialize sparse retriever."""
        self.corpus = []  # List of tokenized documents
        self.chunk_ids = []  # Mapping: corpus index -> chunk_id
        self.bm25 = None
        self.chunks_map = {}  # chunk_id -> DocumentChunk

    def build_index(self, chunks: list[DocumentChunk]) -> None:
        """
        Build BM25 index from document chunks.

        Args:
            chunks: List of DocumentChunk objects
        """
        if not chunks:
            raise ValueError("Cannot build index from empty chunks")

        logger.info(f"Building sparse index for {len(chunks)} chunks...")

        # Store original chunks
        self.chunks_map = {chunk.chunk_id: chunk for chunk in chunks}

        # Tokenize and build corpus
        self.corpus = []
        self.chunk_ids = []

        for chunk in chunks:
            # Simple tokenization: lowercase, split on whitespace, strip punctuation
            tokens = self._tokenize(chunk.text)
            self.corpus.append(tokens)
            self.chunk_ids.append(chunk.chunk_id)

        # Build BM25 index
        self.bm25 = BM25Okapi(self.corpus)

        logger.info(f"Sparse index built: {len(chunks)} documents")

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """
        Search index using BM25.

        Args:
            query: Query text
            top_k: Number of results to return

        Returns:
            List of (chunk_id, bm25_score) tuples, ranked by score desc
        """
        if self.bm25 is None:
            raise ValueError("Index not built. Call build_index() first.")

        # Tokenize query
        query_tokens = self._tokenize(query)

        # Get BM25 scores
        scores = self.bm25.get_scores(query_tokens)

        # Sort by score descending
        scored_chunks = [
            (self.chunk_ids[i], float(scores[i])) for i in range(len(scores))
        ]
        scored_chunks.sort(key=lambda x: x[1], reverse=True)

        # Return top-k
        return scored_chunks[:top_k]

    def _tokenize(self, text: str) -> list[str]:
        """
        Simple tokenization: lowercase, alphanumeric + hyphens.

        Args:
            text: Text to tokenize

        Returns:
            List of tokens
        """
        import re

        # Lowercase and split on non-alphanumeric (keep hyphens for hyphenated words)
        text = text.lower()
        tokens = re.findall(r"\b[\w-]+\b", text)
        return tokens

    def save(self, index_dir: str | Path) -> None:
        """
        Save BM25 corpus and metadata to disk as JSON.

        Args:
            index_dir: Directory to save to
        """
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)

        if self.bm25 is None:
            raise ValueError("No index to save")

        # Save corpus, chunk_ids, and chunk metadata
        data = {
            "corpus": self.corpus,  # Tokenized documents
            "chunk_ids": self.chunk_ids,
            "chunks": {
                cid: {
                    "source_file": chunk.source_file,
                    "page_number": chunk.page_number,
                    "text": chunk.text,
                    "doc_hash": chunk.doc_hash,
                }
                for cid, chunk in self.chunks_map.items()
            },
        }

        corpus_path = index_dir / "sparse_corpus.json"
        with open(corpus_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved BM25 corpus to {corpus_path}")

    def load(self, index_dir: str | Path) -> None:
        """
        Load BM25 corpus and metadata from disk.

        Args:
            index_dir: Directory to load from
        """
        index_dir = Path(index_dir)
        corpus_path = index_dir / "sparse_corpus.json"

        with open(corpus_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.corpus = data["corpus"]
        self.chunk_ids = data["chunk_ids"]

        # Reconstruct chunks_map
        self.chunks_map = {}
        for cid, chunk_data in data["chunks"].items():
            chunk = DocumentChunk(
                chunk_id=cid,
                source_file=chunk_data["source_file"],
                page_number=chunk_data["page_number"],
                text=chunk_data["text"],
                doc_hash=chunk_data["doc_hash"],
                score=None,
            )
            self.chunks_map[cid] = chunk

        # Rebuild BM25
        self.bm25 = BM25Okapi(self.corpus)

        logger.info(f"Loaded BM25 corpus: {len(self.corpus)} documents")
