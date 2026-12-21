"""
Identity Database and Schema Management for CiteGuard Auth.

Managed separately from semantic cache databases under data/auth/auth.db.
"""

import sqlite3
import logging
import threading
from pathlib import Path
from typing import Optional

from app.config import get_data_root

logger = logging.getLogger(__name__)

_init_lock = threading.Lock()
_initialized_db_paths: set[Path] = set()


def get_auth_db_path() -> Path:
    """Get path to auth database, ensuring parent directory exists."""
    auth_dir = get_data_root() / "auth"
    auth_dir.mkdir(parents=True, exist_ok=True)
    return auth_dir / "auth.db"


def init_auth_db() -> None:
    """Initialize SQLite identity database schema idempotently."""
    db_path = get_auth_db_path().resolve()
    with _init_lock:
        if db_path in _initialized_db_paths and db_path.exists():
            return
        logger.info(f"Initializing identity database at {db_path}")

    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")

        # Users table
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                is_platform_admin INTEGER NOT NULL DEFAULT 0,
                is_active INTEGER NOT NULL DEFAULT 1,
                token_version INTEGER NOT NULL DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        # Tenants table
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tenants (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        # Memberships table (one active membership per user in MVP)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memberships (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('tenant_admin', 'tenant_member')),
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY(tenant_id) REFERENCES tenants(id) ON DELETE CASCADE,
                UNIQUE(user_id)
            )
            """
        )

        # Invitations table
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS invitations (
                id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                email TEXT NOT NULL,
                invited_role TEXT NOT NULL CHECK(invited_role IN ('tenant_admin', 'tenant_member')),
                token_hash TEXT NOT NULL,
                created_by TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                expires_at TIMESTAMP NOT NULL,
                accepted_at TIMESTAMP,
                revoked_at TIMESTAMP,
                FOREIGN KEY(tenant_id) REFERENCES tenants(id) ON DELETE CASCADE
            )
            """
        )

        # Auth sessions table
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS auth_sessions (
                jti TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                tenant_id TEXT,
                token_version INTEGER NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                expires_at TIMESTAMP NOT NULL,
                revoked_at TIMESTAMP,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )

        conn.commit()
        _initialized_db_paths.add(db_path)
    logger.info("Identity database schema initialized successfully.")
