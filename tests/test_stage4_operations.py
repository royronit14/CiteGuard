"""
Stage 4 Production Reliability & Operational Readiness Tests.

Tests cover:
- Coordinated SQLite backup, verification, and restoration across auth, tenants, semantic cache, FAISS indexes, BM25 JSON, and uploads.
- Backup failure detection (manifest missing, checksum mismatch, size mismatch).
- Restore safety checks (non-empty destination refusal).
- Enhanced /readyz probe endpoint.
- Request correlation ID middleware and X-Request-ID header.
"""

import pytest
import sqlite3
import json
from pathlib import Path
from fastapi.testclient import TestClient

from app.main import app
from app.ops.backup import create_backup, verify_backup, restore_backup, compute_file_sha256
from app.auth.db import init_auth_db

client = TestClient(app)


def test_comprehensive_backup_verify_restore_roundtrip(tmp_path, monkeypatch):
    """Test full backup creation, verification, and restoration cycle with multi-tenant state."""
    data_root = tmp_path / "data"
    data_root.mkdir(parents=True, exist_ok=True)

    # 1. Auth DB
    auth_dir = data_root / "auth"
    auth_dir.mkdir(parents=True, exist_ok=True)
    auth_db = auth_dir / "auth.db"
    monkeypatch.setattr("app.auth.db.get_auth_db_path", lambda: auth_db)
    init_auth_db()
    with sqlite3.connect(auth_db) as conn:
        conn.execute("INSERT INTO tenants (id, name) VALUES ('t1', 'Tenant Alpha')")
        conn.execute("INSERT INTO tenants (id, name) VALUES ('t2', 'Tenant Beta')")
        conn.commit()

    # 2. Uploads
    uploads_dir = data_root / "uploads"
    t1_upload = uploads_dir / "t1"
    t1_upload.mkdir(parents=True, exist_ok=True)
    (t1_upload / "sample1.pdf").write_bytes(b"%PDF-1.4 dummy pdf content for tenant 1")

    t2_upload = uploads_dir / "t2"
    t2_upload.mkdir(parents=True, exist_ok=True)
    (t2_upload / "sample2.pdf").write_bytes(b"%PDF-1.4 dummy pdf content for tenant 2")

    # 3. Indexes (generations, CURRENT, PREVIOUS, BM25 JSON, FAISS)
    indexes_dir = data_root / "indexes"
    for t_id in ["t1", "t2"]:
        t_idx = indexes_dir / t_id / "gen_20261201_120000"
        t_idx.mkdir(parents=True, exist_ok=True)
        (t_idx / "index.faiss").write_bytes(b"FAISS_DUMMY_BINARY_DATA")
        (t_idx / "bm25_corpus.json").write_text(json.dumps({"corpus": ["doc1", "doc2"]}), encoding="utf-8")
        (indexes_dir / t_id / "CURRENT").write_text("gen_20261201_120000", encoding="utf-8")

    # 4. Semantic cache DBs
    cache_dir = data_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for t_id in ["t1", "t2"]:
        cache_db = cache_dir / f"tenant_{t_id}_semantic_cache.db"
        with sqlite3.connect(cache_db) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS cache (query TEXT, response TEXT)")
            conn.execute("INSERT INTO cache VALUES ('q1', 'r1')")
            conn.commit()

    # Ensure backup module resolves CITEGUARD_DATA_ROOT to tmp_path / "data"
    monkeypatch.setenv("CITEGUARD_DATA_ROOT", str(data_root))
    monkeypatch.chdir(tmp_path)
    # Ensure relative path "data" resolves to tmp_path / "data"
    # Actually, backup.py uses Path("data").resolve(). Let's ensure tmp_path / "data" is correct.

    backup_dest = tmp_path / "backups"
    backup_dir = create_backup(backup_dest)

    assert backup_dir.exists()
    assert (backup_dir / "manifest.json").exists()

    # Verify backup
    assert verify_backup(backup_dir) is True

    # Restore into empty target data root
    restore_target = tmp_path / "restored_data"
    assert restore_backup(backup_dir, restore_target) is True

    # Verify restored state
    restored_auth_db = restore_target / "auth" / "auth.db"
    assert restored_auth_db.exists()
    with sqlite3.connect(restored_auth_db) as conn:
        cursor = conn.execute("SELECT name FROM tenants ORDER BY id")
        rows = cursor.fetchall()
        assert len(rows) == 2
        assert rows[0][0] == "Tenant Alpha"
        assert rows[1][0] == "Tenant Beta"

    # Verify uploads
    assert (restore_target / "uploads" / "t1" / "sample1.pdf").exists()
    assert (restore_target / "uploads" / "t2" / "sample2.pdf").read_bytes() == b"%PDF-1.4 dummy pdf content for tenant 2"

    # Verify indexes & CURRENT pointers
    assert (restore_target / "indexes" / "t1" / "CURRENT").read_text(encoding="utf-8") == "gen_20261201_120000"
    assert (restore_target / "indexes" / "t1" / "gen_20261201_120000" / "bm25_corpus.json").exists()

    # Verify cache DBs
    restored_cache = restore_target / "cache" / "tenant_t1_semantic_cache.db"
    assert restored_cache.exists()
    with sqlite3.connect(restored_cache) as conn:
        cur = conn.execute("SELECT response FROM cache WHERE query = 'q1'")
        assert cur.fetchone()[0] == "r1"


def test_backup_verification_failures(tmp_path):
    """Test verification failures for missing manifest, checksum mismatch, size mismatch."""
    backup_dir = tmp_path / "bad_backup"
    backup_dir.mkdir(parents=True, exist_ok=True)

    # 1. Missing manifest -> verify returns False
    assert verify_backup(backup_dir) is False

    # 2. Create manifest with invalid artifact
    manifest = {
        "manifest_version": "1.0",
        "backup_id": "bad_backup",
        "status": "complete",
        "artifacts": {
            "data/missing.txt": {
                "sha256": "abcdef",
                "size_bytes": 100
            }
        },
        "sqlite_databases": []
    }
    (backup_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Missing artifact file -> verify returns False
    assert verify_backup(backup_dir) is False

    # Create file with wrong size/checksum
    missing_file = backup_dir / "data" / "missing.txt"
    missing_file.parent.mkdir(parents=True, exist_ok=True)
    missing_file.write_text("wrong content", encoding="utf-8")

    assert verify_backup(backup_dir) is False


def test_restore_non_empty_destination_refusal(tmp_path):
    """Test that restore refuses to overwrite a non-empty target directory."""
    backup_dir = tmp_path / "dummy_backup"
    backup_dir.mkdir(parents=True, exist_ok=True)
    (backup_dir / "manifest.json").write_text(json.dumps({"status": "complete", "artifacts": {}, "sqlite_databases": []}), encoding="utf-8")

    target_root = tmp_path / "non_empty_target"
    target_root.mkdir(parents=True, exist_ok=True)
    (target_root / "existing_file.txt").write_text("do not overwrite", encoding="utf-8")

    with pytest.raises(ValueError, match="Target data root must be empty or non-existent"):
        restore_backup(backup_dir, target_root)


def test_readyz_probe_healthy(tmp_path, monkeypatch):
    """Test /readyz probe returns 200 when auth DB and storage are healthy."""
    auth_db = tmp_path / "auth" / "auth.db"
    auth_db.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("app.auth.db.get_auth_db_path", lambda: auth_db)
    init_auth_db()

    response = client.get("/readyz")
    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


def test_correlation_id_middleware():
    """Test that every HTTP response includes X-Request-ID header."""
    response = client.get("/health")
    assert response.status_code == 200
    assert "x-request-id" in response.headers
    req_id = response.headers["x-request-id"]
    assert req_id.startswith("req_")
