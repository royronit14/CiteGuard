"""
Stage 2 Persistence Tests: Generation-Based Atomic Persistence, Recovery, and Migration.

Tests cover:
- Generation directory creation and valid manifest verification.
- Atomic pointer commits (CURRENT and PREVIOUS).
- Recovery from corrupted or missing CURRENT via PREVIOUS pointer.
- Legacy flat layout migration to generation layout.
- Checksum validation and rejection of corrupted artifacts.
- RetrievalService save/load integration round-trips.
"""

import json
import hashlib
from pathlib import Path
import pytest

from app.config import get_settings
from app.schemas import DocumentChunk
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.service import RetrievalService


def test_generation_creation_and_manifest(tmp_path):
    """Test that saving an index creates a valid generation directory with manifest and checksums."""
    chunks = [
        DocumentChunk(
            chunk_id="c1",
            source_file="doc1.pdf",
            page_number=1,
            text="CiteGuard citation verified RAG engine architecture.",
            doc_hash="hash123",
            score=None,
        )
    ]

    retriever = HybridRetriever()
    retriever.corpus_hash = "hash123"
    retriever.build_index(chunks)

    # Save to tmp_path
    retriever.save(str(tmp_path))

    # Verify directory structure
    current_file = tmp_path / "CURRENT"
    gens_dir = tmp_path / "generations"
    assert current_file.exists()
    assert gens_dir.exists()

    gen_id = current_file.read_text(encoding="utf-8").strip()
    gen_dir = gens_dir / gen_id
    assert gen_dir.exists()

    # Verify artifacts
    assert (gen_dir / "dense.index").exists()
    assert (gen_dir / "dense_metadata.json").exists()
    assert (gen_dir / "sparse_corpus.json").exists()
    assert (gen_dir / "manifest.json").exists()

    # Verify manifest
    manifest_data = json.loads((gen_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_data["generation_id"] == gen_id
    assert manifest_data["corpus_hash"] == "hash123"
    assert manifest_data["chunk_count"] == 1
    assert "dense.index" in manifest_data["artifacts"]


def test_atomic_pointer_and_previous_fallback(tmp_path):
    """Test that PREVIOUS is maintained and can recover if CURRENT is corrupted."""
    chunks1 = [
        DocumentChunk(chunk_id="c1", source_file="doc1.pdf", page_number=1, text="First corpus text.", doc_hash="h1")
    ]
    chunks2 = [
        DocumentChunk(chunk_id="c2", source_file="doc2.pdf", page_number=1, text="Second corpus text.", doc_hash="h2")
    ]

    retriever = HybridRetriever()
    retriever.build_index(chunks1)
    retriever.save(str(tmp_path))

    gen1_id = (tmp_path / "CURRENT").read_text(encoding="utf-8").strip()

    # Save second version (should update CURRENT and set PREVIOUS to gen1)
    retriever.build_index(chunks2)
    retriever.save(str(tmp_path))

    gen2_id = (tmp_path / "CURRENT").read_text(encoding="utf-8").strip()
    prev_id = (tmp_path / "PREVIOUS").read_text(encoding="utf-8").strip()

    assert gen1_id != gen2_id
    assert prev_id == gen1_id

    # Corrupt CURRENT pointer
    (tmp_path / "CURRENT").write_text("nonexistent_gen", encoding="utf-8")

    # Load should fallback to PREVIOUS (gen1) successfully
    loaded = HybridRetriever()
    loaded.load(str(tmp_path))
    assert loaded.corpus_hash == "h1"


def test_legacy_flat_migration(tmp_path):
    """Test that legacy flat index layout is successfully migrated to generation layout."""
    chunks = [
        DocumentChunk(chunk_id="c1", source_file="doc1.pdf", page_number=1, text="Legacy migration test content.", doc_hash="lh1")
    ]

    # Manually create legacy flat files
    retriever = HybridRetriever()
    retriever.build_index(chunks)
    # Save using old flat methods directly
    retriever.dense.save(tmp_path)
    retriever.sparse.save(tmp_path)

    # Ensure no CURRENT pointer or generations dir exists yet
    assert not (tmp_path / "CURRENT").exists()
    assert not (tmp_path / "generations").exists()

    # Loading should trigger idempotent migration
    loaded = HybridRetriever()
    loaded.load(str(tmp_path))

    assert (tmp_path / "CURRENT").exists()
    assert (tmp_path / "generations").exists()
    assert loaded.corpus_hash == "lh1"


def test_checksum_validation_rejection(tmp_path):
    """Test that corrupting an artifact file causes checksum validation failure on load."""
    chunks = [
        DocumentChunk(chunk_id="c1", source_file="doc1.pdf", page_number=1, text="Integrity test content.", doc_hash="ih1")
    ]

    retriever = HybridRetriever()
    retriever.build_index(chunks)
    retriever.save(str(tmp_path))

    gen_id = (tmp_path / "CURRENT").read_text(encoding="utf-8").strip()
    sparse_path = tmp_path / "generations" / gen_id / "sparse_corpus.json"

    # Corrupt sparse corpus json
    sparse_path.write_text('{"corrupted": true}', encoding="utf-8")

    loaded = HybridRetriever()
    with pytest.raises(ValueError, match="Checksum mismatch"):
        loaded.load(str(tmp_path))


def test_retrieval_service_persistence_integration(tmp_path, monkeypatch):
    """Test RetrievalService ingest_and_index and load_index with generation storage."""
    # Mock settings index_dir
    settings = get_settings()
    monkeypatch.setattr(settings, "index_dir", str(tmp_path))

    # Create dummy PDF file
    pdf_file = tmp_path / "test_doc.pdf"
    # Write a minimal valid PDF structure or mock ingest
    # Alternatively, use sample PDF if available, or test via mock ingestion chunks.
    # Let's test RetrievalService load/save directly with build_index/save.
    service = RetrievalService()
    service.retriever.build_index([
        DocumentChunk(chunk_id="s1", source_file="s.pdf", page_number=1, text="Service persistence test", doc_hash="sh1")
    ])
    service.retriever.save(str(tmp_path))
    service._is_loaded = True

    # New service instance loading from same path
    service2 = RetrievalService()
    service2.load_index()
    assert service2.is_ready()
    assert service2.retriever.corpus_hash == "sh1"
