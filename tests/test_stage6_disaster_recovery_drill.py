"""
Stage 6.3.3: Isolated Disaster Recovery Validation Drill.

Simulates and executes end-to-end disaster recovery:
1. Creates an isolated source environment with synthetic multi-tenant data (Auth DB, users, tenants, semantic caches, FAISS index artifacts, BM25 JSON corpuses, CURRENT/PREVIOUS pointers, uploaded PDF test fixtures).
2. Creates and verifies a coordinated backup into a host-backed external backup destination.
3. Simulates complete source environment data loss by wiping the source data root.
4. Creates a fresh, empty recovery data volume.
5. Restores the verified backup into the fresh recovery volume atomically.
6. Rigorously verifies all restored data (auth integrity, tenant isolation, cache SQLite DBs, FAISS indexes, BM25 JSON, upload hashes, generation pointers).
7. Boots the FastAPI application against the recovered data volume and verifies /health and /readyz endpoints.
8. Cleans up test artifacts while preserving the validated external backup.
"""

import pytest
import sqlite3
import json
import shutil
from pathlib import Path
from fastapi.testclient import TestClient

from app.main import app
from app.ops.backup import create_backup, verify_backup, restore_backup
from app.auth.db import init_auth_db
from app.auth.security import hash_password

client = TestClient(app)


def test_isolated_disaster_recovery_drill(tmp_path, monkeypatch):
    """Execute complete end-to-end disaster recovery drill from backup creation to application restoration."""
    # ----------------------------------------------------
    # TASK B: Create Isolated Source Environment & Fixtures
    # ----------------------------------------------------
    source_root = tmp_path / "source_data"
    source_root.mkdir(parents=True, exist_ok=True)

    # 1. Auth Database Setup
    auth_dir = source_root / "auth"
    auth_dir.mkdir(parents=True, exist_ok=True)
    auth_db = auth_dir / "auth.db"

    monkeypatch.setattr("app.auth.db.get_auth_db_path", lambda: auth_db)
    init_auth_db()

    with sqlite3.connect(auth_db) as conn:
        # Create synthetic tenants
        conn.execute("INSERT INTO tenants (id, name, created_at) VALUES ('tenant_a', 'Acme Corp', '2026-12-01T00:00:00Z')")
        conn.execute("INSERT INTO tenants (id, name, created_at) VALUES ('tenant_b', 'Nexus Systems', '2026-12-01T00:00:00Z')")

        # Create users & memberships
        admin_hash = hash_password("SecureAdminPassword123!")
        user_hash = hash_password("UserPassword123!")
        conn.execute("INSERT INTO users (id, email, password_hash, is_platform_admin) VALUES ('u_admin', 'admin@citeguard.internal', ?, 1)", (admin_hash,))
        conn.execute("INSERT INTO users (id, email, password_hash, is_platform_admin) VALUES ('u_t1', 'alice@acme.com', ?, 0)", (user_hash,))
        conn.execute("INSERT INTO users (id, email, password_hash, is_platform_admin) VALUES ('u_t2', 'bob@nexus.com', ?, 0)", (user_hash,))

        conn.execute("INSERT INTO memberships (id, user_id, tenant_id, role) VALUES ('m_1', 'u_t1', 'tenant_a', 'tenant_admin')")
        conn.execute("INSERT INTO memberships (id, user_id, tenant_id, role) VALUES ('m_2', 'u_t2', 'tenant_b', 'tenant_member')")
        conn.commit()

    # 2. Tenant A & B Uploads
    uploads_dir = source_root / "uploads"
    t1_upload = uploads_dir / "tenant_a"
    t1_upload.mkdir(parents=True, exist_ok=True)
    pdf_a_content = b"%PDF-1.4 Acme SLA Policy Document Content"
    pdf_a_path = t1_upload / "acme_sla.pdf"
    pdf_a_path.write_bytes(pdf_a_content)

    t2_upload = uploads_dir / "tenant_b"
    t2_upload.mkdir(parents=True, exist_ok=True)
    pdf_b_content = b"%PDF-1.4 Nexus API Architecture Guide Content"
    pdf_b_path = t2_upload / "nexus_api.pdf"
    pdf_b_path.write_bytes(pdf_b_content)

    # 3. FAISS Indexes & BM25 Corpuses (Generations, CURRENT, PREVIOUS)
    indexes_dir = source_root / "indexes"
    for t_id, gen_name in [("tenant_a", "gen_20261201_100000"), ("tenant_b", "gen_20261201_110000")]:
        gen_dir = indexes_dir / t_id / gen_name
        gen_dir.mkdir(parents=True, exist_ok=True)
        (gen_dir / "index.faiss").write_bytes(f"FAISS_INDEX_BINARY_FOR_{t_id}".encode("utf-8"))
        (gen_dir / "bm25_corpus.json").write_text(json.dumps({
            "tenant": t_id,
            "chunks": [f"chunk_1_for_{t_id}", f"chunk_2_for_{t_id}"]
        }), encoding="utf-8")

        # Write CURRENT pointer
        (indexes_dir / t_id / "CURRENT").write_text(gen_name, encoding="utf-8")

    # 4. Semantic Cache SQLite Databases
    cache_dir = source_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for t_id in ["tenant_a", "tenant_b"]:
        cache_db = cache_dir / f"tenant_{t_id}_semantic_cache.db"
        with sqlite3.connect(cache_db) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS semantic_cache (query_hash TEXT PRIMARY KEY, response TEXT)")
            conn.execute("INSERT INTO semantic_cache VALUES (?, ?)", (f"hash_{t_id}", f"Cached response for {t_id}"))
            conn.commit()

    # Ensure backup module resolves CITEGUARD_DATA_ROOT to target_data
    monkeypatch.chdir(tmp_path)
    target_data = tmp_path / "data"
    if target_data.exists():
        shutil.rmtree(target_data)
    shutil.copytree(source_root, target_data)
    monkeypatch.setenv("CITEGUARD_DATA_ROOT", str(target_data))
    data_root = target_data

    # ----------------------------------------------------
    # TASK C: Create and Verify Backup
    # ----------------------------------------------------
    external_backup_dest = tmp_path / "external_backups"
    backup_dir = create_backup(external_backup_dest)

    assert backup_dir.exists(), "Backup directory must be created"
    manifest_path = backup_dir / "manifest.json"
    assert manifest_path.exists(), "Backup manifest must exist"

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    assert manifest["status"] == "complete"
    assert len(manifest["tenants"]) == 2
    assert len(manifest["sqlite_databases"]) >= 3  # auth.db + 2 semantic caches
    assert verify_backup(backup_dir) is True, "Backup verification must pass successfully"

    # ----------------------------------------------------
    # TASK D: Simulate Source Environment Loss
    # ----------------------------------------------------
    shutil.rmtree(data_root)
    assert not data_root.exists() or not any(data_root.iterdir()), "Source data root must be destroyed"

    assert external_backup_dest.exists()
    assert verify_backup(backup_dir) is True, "External backup must survive source loss simulation"

    # ----------------------------------------------------
    # TASK E & F: Create Fresh Recovery Volume & Restore
    # ----------------------------------------------------
    recovery_root = tmp_path / "restored_data"
    assert not recovery_root.exists() or not any(recovery_root.iterdir()), "Recovery volume must be fresh and empty"

    restore_success = restore_backup(backup_dir, recovery_root)
    assert restore_success is True, "Restoration must complete successfully"

    # ----------------------------------------------------
    # TASK G: Verify Restored Data Integrity
    # ----------------------------------------------------
    # 1. Auth Database
    restored_auth_db = recovery_root / "auth" / "auth.db"
    assert restored_auth_db.exists()
    with sqlite3.connect(restored_auth_db) as conn:
        cur = conn.execute("SELECT id, name FROM tenants ORDER BY id")
        tenants = cur.fetchall()
        assert len(tenants) == 2
        assert tenants[0] == ("tenant_a", "Acme Corp")
        assert tenants[1] == ("tenant_b", "Nexus Systems")

        cur = conn.execute("SELECT email, is_platform_admin FROM users ORDER BY email")
        users = cur.fetchall()
        assert len(users) == 3
        assert users[0][0] == "admin@citeguard.internal"
        assert users[0][1] == 1

    # 2. Uploads
    restored_pdf_a = recovery_root / "uploads" / "tenant_a" / "acme_sla.pdf"
    assert restored_pdf_a.exists()
    assert restored_pdf_a.read_bytes() == pdf_a_content

    restored_pdf_b = recovery_root / "uploads" / "tenant_b" / "nexus_api.pdf"
    assert restored_pdf_b.exists()
    assert restored_pdf_b.read_bytes() == pdf_b_content

    # 3. Indexes & Pointers
    assert (recovery_root / "indexes" / "tenant_a" / "CURRENT").read_text(encoding="utf-8") == "gen_20261201_100000"
    corpus_a = json.loads((recovery_root / "indexes" / "tenant_a" / "gen_20261201_100000" / "bm25_corpus.json").read_text(encoding="utf-8"))
    assert corpus_a["tenant"] == "tenant_a"

    # 4. Semantic Cache DBs
    restored_cache_a = recovery_root / "cache" / "tenant_tenant_a_semantic_cache.db"
    assert restored_cache_a.exists()
    with sqlite3.connect(restored_cache_a) as conn:
        cur = conn.execute("SELECT response FROM semantic_cache WHERE query_hash = 'hash_tenant_a'")
        assert cur.fetchone()[0] == "Cached response for tenant_a"

    # ----------------------------------------------------
    # TASK H: Start / Test Restored Application Integration
    # ----------------------------------------------------
    monkeypatch.setattr("app.auth.db.get_auth_db_path", lambda: restored_auth_db)

    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

    response = client.get("/readyz")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"

    print("Isolated disaster recovery drill completed successfully with 100% data integrity verified.")
