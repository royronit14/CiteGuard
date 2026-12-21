"""
Coordinated Backup, Verification, and Restoration Engine for CiteGuard.

Provides robust backup creation using sqlite3 online backup API, integrity checking,
SHA-256 manifest verification, and atomic restoration.
"""

import os
import json
import uuid
import shutil
import hashlib
import sqlite3
import logging
import gc
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List

from app.config import get_data_root

logger = logging.getLogger(__name__)


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 checksum of a file efficiently by streaming chunks."""
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            sha.update(chunk)
    return sha.hexdigest()


def verify_sqlite_integrity(db_path: Path) -> bool:
    """Run PRAGMA integrity_check on SQLite database."""
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.execute("PRAGMA integrity_check;")
        row = cursor.fetchone()
        cursor.close()
        conn.close()
        gc.collect()
        return row and row[0] == "ok"
    except Exception as e:
        logger.error(f"SQLite integrity check failed for {db_path}: {e}")
        return False


def backup_sqlite_db(src_path: Path, dest_path: Path) -> bool:
    """Backup SQLite database using online backup API."""
    try:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if dest_path.exists():
            dest_path.unlink()

        src_conn = sqlite3.connect(src_path)
        dest_conn = sqlite3.connect(dest_path)
        with dest_conn:
            src_conn.backup(dest_conn)
        src_conn.close()
        dest_conn.close()
        gc.collect()

        return verify_sqlite_integrity(dest_path)
    except Exception as e:
        logger.error(f"Failed to backup SQLite database {src_path} to {dest_path}: {e}")
        return False


def create_backup(destination_dir: str | Path) -> Path:
    """
    Create a full, coordinated backup of the CiteGuard data root into a staging directory,
    verify the staged backup, and publish it atomically via directory rename.
    """
    dest_path = Path(destination_dir)
    dest_path.mkdir(parents=True, exist_ok=True)

    backup_id = f"backup_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    staging_dir = dest_path / f"staging_{backup_id}"
    final_backup_dir = dest_path / backup_id

    if staging_dir.exists():
        shutil.rmtree(staging_dir, ignore_errors=True)
    staging_dir.mkdir(parents=True, exist_ok=True)

    data_root = get_data_root().resolve()
    staging_data_root = staging_dir / "data"
    staging_data_root.mkdir(parents=True, exist_ok=True)

    sqlite_dbs_backed_up = []
    tenants_found = set()

    try:
        # 1. Backup auth db using dynamic import of get_auth_db_path()
        from app.auth.db import get_auth_db_path
        auth_db = get_auth_db_path().resolve()
        if auth_db.exists():
            try:
                rel_auth = auth_db.relative_to(data_root)
            except ValueError:
                rel_auth = Path("auth/auth.db")

            dest_auth_db = staging_data_root / rel_auth
            success = backup_sqlite_db(auth_db, dest_auth_db)
            if not success:
                raise RuntimeError(f"Identity database integrity check failed during backup of {auth_db}")
            sqlite_dbs_backed_up.append(str(dest_auth_db.relative_to(staging_dir)).replace("\\", "/"))

        # 2. Backup tenant uploads
        uploads_dir = data_root / "uploads"
        if uploads_dir.exists():
            for tenant_dir in uploads_dir.iterdir():
                if tenant_dir.is_dir():
                    tenants_found.add(tenant_dir.name)
                    dest_tenant_upload = staging_data_root / "uploads" / tenant_dir.name
                    dest_tenant_upload.mkdir(parents=True, exist_ok=True)
                    for pdf in tenant_dir.glob("*.pdf"):
                        if pdf.is_file():
                            shutil.copy2(pdf, dest_tenant_upload / pdf.name)

        # 3. Backup tenant indexes (generations, CURRENT, PREVIOUS)
        indexes_dir = data_root / "indexes"
        if indexes_dir.exists():
            for tenant_dir in indexes_dir.iterdir():
                if tenant_dir.is_dir():
                    tenants_found.add(tenant_dir.name)
                    dest_tenant_index = staging_data_root / "indexes" / tenant_dir.name
                    shutil.copytree(tenant_dir, dest_tenant_index, dirs_exist_ok=True)

        # 4. Backup tenant semantic caches
        cache_dir = data_root / "cache"
        if cache_dir.exists():
            for cache_file in cache_dir.glob("tenant_*_semantic_cache.db"):
                if cache_file.is_file():
                    dest_cache = staging_data_root / "cache" / cache_file.name
                    success = backup_sqlite_db(cache_file, dest_cache)
                    if not success:
                        raise RuntimeError(f"Semantic cache integrity check failed during backup of {cache_file}")
                    sqlite_dbs_backed_up.append(str(dest_cache.relative_to(staging_dir)).replace("\\", "/"))

        # 5. Compute checksums and inventory all files in staging_data_root
        artifacts_meta = {}
        for root, dirs, files in os.walk(staging_data_root):
            for file in files:
                file_p = Path(root) / file
                rel_p = file_p.relative_to(staging_dir)
                sha = compute_file_sha256(file_p)
                size = file_p.stat().st_size
                artifacts_meta[str(rel_p).replace("\\", "/")] = {
                    "sha256": sha,
                    "size_bytes": size,
                }

        # 6. Create Manifest
        manifest = {
            "manifest_version": "1.0",
            "backup_id": backup_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "tenants": sorted(list(tenants_found)),
            "sqlite_databases": sqlite_dbs_backed_up,
            "artifacts": artifacts_meta,
            "status": "complete",
        }

        manifest_path = staging_dir / "manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2)

        # 7. Verify staging backup prior to final atomic publication
        if not verify_backup(staging_dir):
            raise RuntimeError("Staging backup verification failed prior to publication.")

        # 8. Promote staging dir to final backup dir atomically using os.replace
        if final_backup_dir.exists():
            shutil.rmtree(final_backup_dir, ignore_errors=True)

        final_backup_dir.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging_dir, final_backup_dir)
        gc.collect()

        logger.info(f"Coordinated backup created successfully at {final_backup_dir}")
        return final_backup_dir

    except Exception as e:
        logger.error(f"Backup failed: {e}")
        if staging_dir.exists():
            try:
                shutil.rmtree(staging_dir, ignore_errors=True)
            except Exception:
                pass
        raise


def verify_backup(backup_dir: str | Path) -> bool:
    """
    Verify backup integrity: manifest schema, file existence, SHA-256 checksums,
    file sizes, and SQLite integrity check.
    """
    b_path = Path(backup_dir)
    manifest_path = b_path / "manifest.json"

    if not manifest_path.exists():
        logger.error("Backup verification failed: missing manifest.json")
        return False

    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        if manifest.get("status") != "complete":
            logger.error("Backup verification failed: backup status is not complete")
            return False

        artifacts = manifest.get("artifacts", {})
        for rel_path, meta in artifacts.items():
            if ".." in rel_path or os.path.isabs(rel_path):
                logger.error(f"Backup verification failed: unsafe path in manifest: {rel_path}")
                return False

            file_path = b_path / rel_path
            if not file_path.exists():
                logger.error(f"Backup verification failed: missing artifact {rel_path}")
                return False

            if file_path.stat().st_size != meta.get("size_bytes"):
                logger.error(f"Backup verification failed: size mismatch for {rel_path}")
                return False

            actual_sha = compute_file_sha256(file_path)
            if actual_sha != meta.get("sha256"):
                logger.error(f"Backup verification failed: checksum mismatch for {rel_path}")
                return False

        for rel_db in manifest.get("sqlite_databases", []):
            db_path = b_path / rel_db
            if db_path.exists() and db_path.suffix == ".db":
                if not verify_sqlite_integrity(db_path):
                    logger.error(f"Backup verification failed: SQLite integrity check failed for {rel_db}")
                    return False

        gc.collect()
        logger.info("Backup verification passed successfully.")
        return True

    except Exception as e:
        logger.error(f"Backup verification error: {e}")
        return False


def restore_backup(backup_dir: str | Path, target_data_root: str | Path) -> bool:
    """
    Restore backup into a target data root atomically.
    Target data root must be empty or non-existent.
    """
    b_path = Path(backup_dir)
    target_path = Path(target_data_root)

    if target_path.exists() and any(target_path.iterdir()):
        logger.error("Restore refused: target data root is not empty.")
        raise ValueError("Target data root must be empty or non-existent.")

    if not verify_backup(b_path):
        raise ValueError("Backup verification failed. Aborting restore.")

    staging_target = target_path.parent / f"staging_restore_{uuid.uuid4().hex[:8]}"
    if staging_target.exists():
        shutil.rmtree(staging_target, ignore_errors=True)
    staging_target.mkdir(parents=True, exist_ok=True)

    try:
        backup_data_root = b_path / "data"
        if not backup_data_root.exists():
            raise FileNotFoundError("Backup does not contain 'data/' directory.")

        shutil.copytree(backup_data_root, staging_target, dirs_exist_ok=True)

        for db_file in staging_target.rglob("*.db"):
            if not verify_sqlite_integrity(db_file):
                raise RuntimeError(f"Restored SQLite database failed integrity check: {db_file}")

        target_path.parent.mkdir(parents=True, exist_ok=True)
        if target_path.exists():
            if any(target_path.iterdir()):
                raise ValueError("Target data root became non-empty during restore staging.")
            target_path.rmdir()

        os.replace(staging_target, target_path)
        gc.collect()

        logger.info(f"Successfully restored backup from {b_path} to {target_path}")
        return True

    except Exception as e:
        logger.error(f"Restore failed: {e}")
        if staging_target.exists():
            try:
                shutil.rmtree(staging_target, ignore_errors=True)
            except Exception:
                pass
        raise


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)
    if len(sys.argv) < 2:
        print("Usage: python -m app.ops.backup [create|verify|restore] ...")
        sys.exit(1)
    cmd = sys.argv[1]
    if cmd == "create":
        dest = sys.argv[2] if len(sys.argv) > 2 else str(get_data_root() / "backups")
        res = create_backup(dest)
        print(f"Created backup: {res}")
    elif cmd == "verify":
        bdir = sys.argv[2] if len(sys.argv) > 2 else "."
        ok = verify_backup(bdir)
        print(f"Verification result: {ok}")
        sys.exit(0 if ok else 1)
    elif cmd == "restore":
        bdir = sys.argv[2] if len(sys.argv) > 2 else "."
        target = sys.argv[3] if len(sys.argv) > 3 else str(get_data_root())
        ok = restore_backup(bdir, target)
        print(f"Restore result: {ok}")
    else:
        print(f"Unknown command: {cmd}")
        sys.exit(1)
