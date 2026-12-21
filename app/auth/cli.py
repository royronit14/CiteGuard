"""
CLI Commands for CiteGuard Authentication, Legacy Migration, and Operations Backup/Restore.

Usage:
  python -m app.auth.cli bootstrap-platform-admin
  python -m app.auth.cli migrate-legacy --tenant-id <UUID>
  python -m app.auth.cli backup --destination <backup-dir>
  python -m app.auth.cli verify-backup --source <backup-dir>
  python -m app.auth.cli restore --source <backup-dir> --target-data-root <target-dir> --confirm
"""

import sys
import argparse
import getpass
import sqlite3
import shutil
from pathlib import Path

from app.auth.db import init_auth_db, get_auth_db_path
from app.auth.service import AuthService, get_tenant_index_dir, get_tenant_upload_dir
from app.config import get_data_root
from app.retrieval.hybrid import HybridRetriever
from app.ops.backup import create_backup, verify_backup, restore_backup


def bootstrap_admin():
    """Interactive CLI command to bootstrap initial platform administrator."""
    print("=== CiteGuard Platform Administrator Bootstrap ===")
    email = input("Enter platform admin email: ").strip()
    if not email or "@" not in email:
        print("Error: Invalid email address.", file=sys.stderr)
        sys.exit(1)

    password = getpass.getpass("Enter secure password (min 15 chars): ")
    confirm = getpass.getpass("Confirm secure password: ")

    if password != confirm:
        print("Error: Passwords do not match.", file=sys.stderr)
        sys.exit(1)

    if len(password) < 15:
        print("Error: Password must be at least 15 characters long.", file=sys.stderr)
        sys.exit(1)

    try:
        auth_service = AuthService()
        user_id = auth_service.bootstrap_platform_admin(email, password)
        print(f"\nSUCCESS: Platform administrator created successfully! (User ID: {user_id})")
    except Exception as e:
        print(f"\nERROR: Failed to bootstrap platform admin: {e}", file=sys.stderr)
        sys.exit(1)


def migrate_legacy(tenant_id: str):
    """
    Migrate legacy global index and uploads into a target tenant workspace.
    """
    print(f"=== CiteGuard Legacy Corpus Migration to Tenant {tenant_id} ===")

    auth_db_path = get_auth_db_path()
    if not auth_db_path.exists():
        print("Error: Auth database not found. Initialize authentication first.", file=sys.stderr)
        sys.exit(1)

    with sqlite3.connect(auth_db_path) as conn:
        cursor = conn.execute("SELECT name, is_active FROM tenants WHERE id = ?", (tenant_id,))
        row = cursor.fetchone()
        if not row:
            print(f"Error: Tenant ID {tenant_id} does not exist.", file=sys.stderr)
            sys.exit(1)
        tenant_name, is_active = row
        if not is_active:
            print(f"Error: Tenant {tenant_id} is inactive.", file=sys.stderr)
            sys.exit(1)

    target_index_dir = get_tenant_index_dir(tenant_id)
    target_upload_dir = get_tenant_upload_dir(tenant_id)

    if (target_index_dir / "CURRENT").exists() or (target_index_dir / "dense.index").exists():
        print(f"Error: Target tenant {tenant_id} already contains an indexed corpus. Migration refused.", file=sys.stderr)
        sys.exit(1)

    legacy_index_dir = get_data_root() / "indexes"
    legacy_upload_dir = get_data_root() / "uploads"

    has_legacy_index = (legacy_index_dir / "CURRENT").exists() or (legacy_index_dir / "dense.index").exists()
    if not has_legacy_index:
        print("Error: No legacy global index found to migrate.", file=sys.stderr)
        sys.exit(1)

    print(f"Migrating legacy index from {legacy_index_dir} to {target_index_dir}...")

    try:
        retriever = HybridRetriever()
        retriever.load(str(legacy_index_dir))
        retriever.save(str(target_index_dir))

        if legacy_upload_dir.exists():
            for pdf_file in legacy_upload_dir.glob("*.pdf"):
                if pdf_file.is_file():
                    dest_file = target_upload_dir / pdf_file.name
                    if not dest_file.exists():
                        shutil.copy2(pdf_file, dest_file)
                        print(f"  Copied upload: {pdf_file.name}")

        print(f"\nSUCCESS: Legacy corpus successfully migrated to tenant '{tenant_name}' ({tenant_id})!")
        print("Original legacy source files were preserved unchanged.")

    except Exception as e:
        print(f"\nERROR: Migration failed: {e}", file=sys.stderr)
        if target_index_dir.exists():
            try:
                shutil.rmtree(target_index_dir)
            except Exception:
                pass
        sys.exit(1)


def run_backup(destination: str):
    """Run coordinated backup."""
    print(f"=== CiteGuard Coordinated Backup ===")
    try:
        backup_path = create_backup(destination)
        print(f"SUCCESS: Backup created at {backup_path}")
    except Exception as e:
        print(f"ERROR: Backup failed: {e}", file=sys.stderr)
        sys.exit(1)


def run_verify_backup(source: str):
    """Verify backup integrity."""
    print(f"=== CiteGuard Backup Verification ===")
    if verify_backup(source):
        print("SUCCESS: Backup integrity verified successfully.")
    else:
        print("ERROR: Backup verification failed.", file=sys.stderr)
        sys.exit(1)


def run_restore(source: str, target_data_root: str, confirm: bool):
    """Restore backup into target data root."""
    print(f"=== CiteGuard Coordinated Restore ===")
    if not confirm:
        print("Error: --confirm flag is required to perform data restore.", file=sys.stderr)
        sys.exit(1)

    try:
        restore_backup(source, target_data_root)
        print(f"SUCCESS: Data successfully restored to {target_data_root}")
    except Exception as e:
        print(f"ERROR: Restore failed: {e}", file=sys.stderr)
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="CiteGuard Auth, Migration & Operations CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("bootstrap-platform-admin", help="Bootstrap initial platform admin")

    migrate_parser = subparsers.add_parser("migrate-legacy", help="Migrate legacy global corpus to target tenant")
    migrate_parser.add_argument("--tenant-id", required=True, help="Target tenant UUID")

    backup_parser = subparsers.add_parser("backup", help="Create coordinated backup")
    backup_parser.add_argument("--destination", required=True, help="Destination directory for backup")

    verify_parser = subparsers.add_parser("verify-backup", help="Verify backup integrity")
    verify_parser.add_argument("--source", required=True, help="Source backup directory")

    restore_parser = subparsers.add_parser("restore", help="Restore backup to target data root")
    restore_parser.add_argument("--source", required=True, help="Source backup directory")
    restore_parser.add_argument("--target-data-root", required=True, help="Target data directory (must be empty)")
    restore_parser.add_argument("--confirm", action="store_true", help="Confirmation flag required for restore")

    args = parser.parse_args()

    if args.command == "bootstrap-platform-admin":
        bootstrap_admin()
    elif args.command == "migrate-legacy":
        migrate_legacy(args.tenant_id)
    elif args.command == "backup":
        run_backup(args.destination)
    elif args.command == "verify-backup":
        run_verify_backup(args.source)
    elif args.command == "restore":
        run_restore(args.source, args.target_data_root, args.confirm)


if __name__ == "__main__":
    main()
