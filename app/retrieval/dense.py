"""
Dense Retriever: FAISS-based vector search with local embeddings.

Uses FastEmbed for ONNX CPU embeddings with L2 normalization.
"""

import json
import logging
import numpy as np
from pathlib import Path
from typing import Optional

import faiss
from fastembed import TextEmbedding

from app.config import get_settings
from app.schemas import DocumentChunk

logger = logging.getLogger(__name__)


class DenseRetriever:
    """FAISS-based dense vector retrieval."""

    def __init__(self, embedding_model: Optional[str] = None):
        """
        Initialize dense retriever with FastEmbed.

        Args:
            embedding_model: Model ID (default from config)
        """
        settings = get_settings()
        self.embedding_model = embedding_model or settings.embedding_model

        logger.info(f"Loading FastEmbed model: {self.embedding_model}")
        self.embedder = TextEmbedding(model=self.embedding_model)

        self.index = None
        self.embeddings_array = None
        self.chunk_ids = []  # Mapping: index position -> chunk_id

    def build_index(self, chunks: list[DocumentChunk]) -> None:
        """
        Build FAISS index from document chunks.

        Embeds all chunks and creates L2-normalized FAISS index.

        Args:
            chunks: List of DocumentChunk objects
        """
        if not chunks:
            raise ValueError("Cannot build index from empty chunks")

        logger.info(f"Building dense index for {len(chunks)} chunks...")

        # Extract texts
        texts = [chunk.text for chunk in chunks]

        # Generate embeddings using FastEmbed
        # embed() returns a generator of numpy arrays
        embeddings_list = list(self.embedder.embed(texts))
        embeddings = np.array(embeddings_list, dtype=np.float32)

        logger.info(f"Generated embeddings shape: {embeddings.shape}")

        # L2 normalize for cosine similarity via inner product
        faiss.normalize_L2(embeddings)

        # Create index (IndexFlatIP = inner product, optimized for normalized vectors)
        embedding_dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(embedding_dim)
        self.index.add(embeddings)

        self.embeddings_array = embeddings
        self.chunk_ids = [chunk.chunk_id for chunk in chunks]

        logger.info(f"Dense index built: {len(chunks)} vectors, dim={embedding_dim}")

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """
        Search index for most similar chunks.

        Args:
            query: Query text
            top_k: Number of results to return

        Returns:
            List of (chunk_id, similarity_score) tuples, ranked by similarity desc
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")

        # Embed query
        query_embedding = np.array(
            list(self.embedder.embed([query]))[0], dtype=np.float32
        ).reshape(1, -1)

        # Normalize query
        faiss.normalize_L2(query_embedding)

        # Search
        distances, indices = self.index.search(query_embedding, min(top_k, len(self.chunk_ids)))

        # Convert to (chunk_id, score) tuples
        results = []
        for i, idx in enumerate(indices[0]):
            if idx >= 0:  # -1 means no result
                chunk_id = self.chunk_ids[idx]
                score = float(distances[0][i])
                results.append((chunk_id, score))

        return results

    def save(self, index_dir: str | Path) -> None:
        """
        Save FAISS index and metadata to disk.

        Args:
            index_dir: Directory to save to
        """
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)

        if self.index is None:
            raise ValueError("No index to save")

        # Save FAISS index
        index_path = index_dir / "dense.index"
        faiss.write_index(self.index, str(index_path))
        logger.info(f"Saved FAISS index to {index_path}")

        # Save chunk_id mapping
        metadata_path = index_dir / "dense_metadata.json"
        metadata = {
            "chunk_ids": self.chunk_ids,
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embeddings_array.shape[1] if self.embeddings_array is not None else None,
            "corpus_hash": getattr(self, "corpus_hash", None),
        }
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"Saved metadata to {metadata_path}")

    def load(self, index_dir: str | Path) -> None:
        """
        Load FAISS index and metadata from disk.

        Args:
            index_dir: Directory to load from
        """
        index_dir = Path(index_dir)

        # Load FAISS index
        index_path = index_dir / "dense.index"
        self.index = faiss.read_index(str(index_path))
        logger.info(f"Loaded FAISS index from {index_path}")

        # Load metadata
        metadata_path = index_dir / "dense_metadata.json"
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        self.chunk_ids = metadata["chunk_ids"]
        logger.info(f"Loaded metadata: {len(self.chunk_ids)} chunk_ids")
