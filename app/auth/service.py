"""
Authentication and Multi-Tenancy Service Layer.

Manages users, workspaces, invitations, sessions, and tenant-scoped services.
"""

import sqlite3
import hashlib
import secrets
import uuid
import logging
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional, List, Dict, Any

from app.auth.db import get_auth_db_path, init_auth_db
from app.auth.security import hash_password, verify_password, dummy_verify_password, create_access_token
from app.config import get_data_root
from app.retrieval.service import RetrievalService
from app.cache.semantic_cache import SemanticCache
from app.ops.logging import log_security_audit_event

logger = logging.getLogger(__name__)


# Tenant-scoped service registry
_tenant_retrieval_services: Dict[str, RetrievalService] = {}
_tenant_semantic_caches: Dict[str, SemanticCache] = {}


def get_tenant_upload_dir(tenant_id: str) -> Path:
    """Get secure tenant upload directory."""
    path = get_data_root() / f"uploads/{tenant_id}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_tenant_index_dir(tenant_id: str) -> Path:
    """Get secure tenant index directory."""
    path = get_data_root() / f"indexes/{tenant_id}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_tenant_cache_db_path(tenant_id: str) -> Path:
    """Get secure tenant semantic cache database path."""
    cache_dir = get_data_root() / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"tenant_{tenant_id}_semantic_cache.db"


def get_tenant_retrieval_service(tenant_id: str) -> RetrievalService:
    """Get or initialize tenant-scoped RetrievalService instance."""
    if tenant_id not in _tenant_retrieval_services:
        index_dir = get_tenant_index_dir(tenant_id)
        service = RetrievalService(index_dir=index_dir)
        # Try loading index if CURRENT pointer exists
        if (index_dir / "CURRENT").exists() or (index_dir / "dense.index").exists():
            try:
                service.load_index()
            except Exception as e:
                logger.warning(f"Could not load index for tenant {tenant_id}: {e}")
        _tenant_retrieval_services[tenant_id] = service
    return _tenant_retrieval_services[tenant_id]


def get_tenant_semantic_cache(tenant_id: str) -> SemanticCache:
    """Get or initialize tenant-scoped SemanticCache instance."""
    if tenant_id not in _tenant_semantic_caches:
        cache_db_path = get_tenant_cache_db_path(tenant_id)
        cache_dir = cache_db_path.parent
        _tenant_semantic_caches[tenant_id] = SemanticCache(cache_dir=str(cache_dir), db_path=cache_db_path)
    return _tenant_semantic_caches[tenant_id]


class AuthService:
    """Authentication and workspace management service."""

    def __init__(self):
        init_auth_db()

    def bootstrap_platform_admin(self, email: str, password: str) -> str:
        """Bootstrap initial platform administrator."""
        email = email.lower().strip()
        db_path = get_auth_db_path()

        with sqlite3.connect(db_path) as conn:
            conn.execute("PRAGMA foreign_keys = ON;")
            cursor = conn.execute("SELECT COUNT(*) FROM users WHERE is_platform_admin = 1")
            count = cursor.fetchone()[0]
            if count > 0:
                raise ValueError("Platform administrator already exists.")

            user_id = str(uuid.uuid4())
            pw_hash = hash_password(password)
            now = datetime.now(timezone.utc).isoformat()

            conn.execute(
                """
                INSERT INTO users (id, email, password_hash, is_platform_admin, is_active, token_version, created_at, updated_at)
                VALUES (?, ?, ?, 1, 1, 1, ?, ?)
                """,
                (user_id, email, pw_hash, now, now),
            )
            conn.commit()
        log_security_audit_event("platform_admin_bootstrap", "success", actor_user_id=user_id)
        logger.info(f"Platform administrator bootstrapped successfully: {email}")
        return user_id

    def create_workspace(self, admin_email: str, workspace_name: str, creator_user_id: str) -> tuple[str, str, str]:
        """
        Create a tenant workspace and issue initial tenant_admin invitation.
        Returns: (tenant_id, tenant_name, raw_invitation_token)
        """
        admin_email = admin_email.lower().strip()
        tenant_id = str(uuid.uuid4())
        tenant_name = workspace_name.strip()
        db_path = get_auth_db_path()

        with sqlite3.connect(db_path) as conn:
            conn.execute("PRAGMA foreign_keys = ON;")
            now = datetime.now(timezone.utc).isoformat()

            conn.execute(
                """
                INSERT INTO tenants (id, name, is_active, created_at, updated_at)
                VALUES (?, ?, 1, ?, ?)
                """,
                (tenant_id, tenant_name, now, now),
            )

            # Create invitation for tenant admin
            invite_id = str(uuid.uuid4())
            raw_token = secrets.token_urlsafe(32)
            token_hash = hashlib.sha256(raw_token.encode()).hexdigest()
            expires_at = (datetime.now(timezone.utc) + timedelta(hours=24)).isoformat()

            conn.execute(
                """
                INSERT INTO invitations (id, tenant_id, email, invited_role, token_hash, created_by, created_at, expires_at)
                VALUES (?, ?, ?, 'tenant_admin', ?, ?, ?, ?)
                """,
                (invite_id, tenant_id, admin_email, token_hash, creator_user_id, now, expires_at),
            )
            conn.commit()

        log_security_audit_event("workspace_created", "success", actor_user_id=creator_user_id, tenant_id=tenant_id)
        logger.info(f"Workspace '{tenant_name}' ({tenant_id}) created with admin invite for {admin_email}")
        return tenant_id, tenant_name, raw_token

    def invite_member(self, tenant_id: str, email: str, creator_user_id: str) -> str:
        """
        Invite a tenant member (tenant_member role). Returns raw invitation token.
        """
        email = email.lower().strip()
        invite_id = str(uuid.uuid4())
        raw_token = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(raw_token.encode()).hexdigest()
        now = datetime.now(timezone.utc).isoformat()
        expires_at = (datetime.now(timezone.utc) + timedelta(hours=24)).isoformat()
        db_path = get_auth_db_path()

        with sqlite3.connect(db_path) as conn:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute(
                """
                INSERT INTO invitations (id, tenant_id, email, invited_role, token_hash, created_by, created_at, expires_at)
                VALUES (?, ?, ?, 'tenant_member', ?, ?, ?, ?)
                """,
                (invite_id, tenant_id, email, token_hash, creator_user_id, now, expires_at),
            )
            conn.commit()

        log_security_audit_event("member_invited", "success", actor_user_id=creator_user_id, tenant_id=tenant_id)
        logger.info(f"Invitation created for {email} in tenant {tenant_id}")
        return raw_token

    def register_user(self, raw_token: str, password: str) -> tuple[str, str]:
        """
        Register a new user using a valid invitation token.
        Returns: (user_id, tenant_id)
        """
        token_hash = hashlib.sha256(raw_token.encode()).hexdigest()
        db_path = get_auth_db_path()

        with sqlite3.connect(db_path) as conn:
            conn.execute("PRAGMA foreign_keys = ON;")
            cursor = conn.execute(
                """
                SELECT id, tenant_id, email, invited_role, expires_at, accepted_at, revoked_at
                FROM invitations WHERE token_hash = ?
                """,
                (token_hash,),
            )
            row = cursor.fetchone()
            if not row:
                raise ValueError("Invalid invitation token.")

            invite_id, tenant_id, email, invited_role, expires_at_str, accepted_at, revoked_at = row

            if accepted_at is not None:
                raise ValueError("Invitation has already been accepted.")
            if revoked_at is not None:
                raise ValueError("Invitation has been revoked.")

            expires_at = datetime.fromisoformat(expires_at_str)
            if datetime.now(timezone.utc) > expires_at:
                raise ValueError("Invitation has expired.")

            # Check if user already exists
            cursor = conn.execute("SELECT id FROM users WHERE email = ?", (email,))
            user_row = cursor.fetchone()
            if user_row:
                raise ValueError("An account with this email already exists.")

            user_id = str(uuid.uuid4())
            pw_hash = hash_password(password)
            now = datetime.now(timezone.utc).isoformat()

            conn.execute(
                """
                INSERT INTO users (id, email, password_hash, is_platform_admin, is_active, token_version, created_at, updated_at)
                VALUES (?, ?, ?, 0, 1, 1, ?, ?)
                """,
                (user_id, email, pw_hash, now, now),
            )

            membership_id = str(uuid.uuid4())
            conn.execute(
                """
                INSERT INTO memberships (id, user_id, tenant_id, role, is_active, created_at)
                VALUES (?, ?, ?, ?, 1, ?)
                """,
                (membership_id, user_id, tenant_id, invited_role, now),
            )

            conn.execute(
                "UPDATE invitations SET accepted_at = ? WHERE id = ?",
                (now, invite_id),
            )
            conn.commit()

        log_security_audit_event("user_registered", "success", actor_user_id=user_id, tenant_id=tenant_id)
        logger.info(f"User {email} registered successfully in tenant {tenant_id}")
        return user_id, tenant_id

    def signup_user(
        self, email: str, password: str, workspace_name: Optional[str] = None
    ) -> tuple[str, str, str, dict]:
        """
        Self-service user signup: creates a personal workspace, tenant_admin user, and active session.
        Returns: (access_token, user_id, tenant_id, user_metadata)
        """
        email = email.lower().strip()
        if not email or "@" not in email or "." not in email.split("@")[-1]:
            raise ValueError("Invalid email address.")

        tenant_name = (workspace_name or "").strip() or f"{email.split('@')[0]}'s Workspace"
        db_path = get_auth_db_path()
        pw_hash = hash_password(password)

        user_id = str(uuid.uuid4())
        tenant_id = str(uuid.uuid4())
        membership_id = str(uuid.uuid4())
        jti = str(uuid.uuid4())
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        expires_at = (now_dt + timedelta(minutes=60)).isoformat()

        with sqlite3.connect(db_path) as conn:
            conn.execute("PRAGMA foreign_keys = ON;")
            cursor = conn.execute("SELECT id FROM users WHERE email = ?", (email,))
            if cursor.fetchone():
                raise ValueError("An account with this email already exists.")

            conn.execute(
                """
                INSERT INTO tenants (id, name, is_active, created_at, updated_at)
                VALUES (?, ?, 1, ?, ?)
                """,
                (tenant_id, tenant_name, now, now),
            )
            conn.execute(
                """
                INSERT INTO users (id, email, password_hash, is_platform_admin, is_active, token_version, created_at, updated_at)
                VALUES (?, ?, ?, 0, 1, 1, ?, ?)
                """,
                (user_id, email, pw_hash, now, now),
            )
            conn.execute(
                """
                INSERT INTO memberships (id, user_id, tenant_id, role, is_active, created_at)
                VALUES (?, ?, ?, 'tenant_admin', 1, ?)
                """,
                (membership_id, user_id, tenant_id, now),
            )
            conn.execute(
                """
                INSERT INTO auth_sessions (jti, user_id, tenant_id, token_version, created_at, expires_at)
                VALUES (?, ?, ?, 1, ?, ?)
                """,
                (jti, user_id, tenant_id, now, expires_at),
            )
            conn.commit()

        access_token = create_access_token(
            user_id=user_id,
            jti=jti,
            token_version=1,
            tenant_id=tenant_id,
            expires_delta=timedelta(minutes=60),
        )
        user_metadata = {
            "id": user_id,
            "email": email,
            "is_platform_admin": False,
            "role": "tenant_admin",
            "tenant_id": tenant_id,
        }
        log_security_audit_event("user_signup", "success", actor_user_id=user_id, tenant_id=tenant_id)
        logger.info(f"Self-service signup completed for {email} in tenant {tenant_id}")
        return access_token, user_id, tenant_id, user_metadata

    def authenticate_user(self, email: str, password: str) -> tuple[str, str, Optional[str], str, dict]:
        """
        Authenticate user and create session/token.
        Returns: (access_token, user_id, tenant_id, role, user_metadata)
        """
        email = email.lower().strip()
        db_path = get_auth_db_path()

        with sqlite3.connect(db_path) as conn:
            conn.execute("PRAGMA foreign_keys = ON;")
            cursor = conn.execute(
                """
                SELECT id, password_hash, is_platform_admin, is_active, token_version
                FROM users WHERE email = ?
                """,
                (email,),
            )
            row = cursor.fetchone()

            if not row:
                dummy_verify_password()
                log_security_audit_event("login_failure", "failure", reason="invalid_credentials")
                raise ValueError("Invalid email or password.")

            user_id, password_hash, is_platform_admin, is_active, token_version = row

            if not is_active or not verify_password(password, password_hash):
                log_security_audit_event("login_failure", "failure", actor_user_id=user_id, reason="invalid_credentials")
                raise ValueError("Invalid email or password.")

            tenant_id = None
            role = "platform_admin" if is_platform_admin else "tenant_member"

            if not is_platform_admin:
                cursor = conn.execute(
                    """
                    SELECT tenant_id, role, is_active FROM memberships
                    WHERE user_id = ? AND is_active = 1
                    """,
                    (user_id,),
                )
                m_row = cursor.fetchone()
                if not m_row:
                    raise ValueError("User has no active workspace membership.")
                tenant_id, role, m_active = m_row
                if not m_active:
                    raise ValueError("User workspace membership is inactive.")

                # Verify tenant active
                cursor = conn.execute("SELECT is_active FROM tenants WHERE id = ?", (tenant_id,))
                t_row = cursor.fetchone()
                if not t_row or not t_row[0]:
                    raise ValueError("Workspace is inactive.")

            # Create session
            jti = str(uuid.uuid4())
            now = datetime.now(timezone.utc)
            expires_at = now + timedelta(minutes=60)
            now_str = now.isoformat()
            expires_str = expires_at.isoformat()

            conn.execute(
                """
                INSERT INTO auth_sessions (jti, user_id, tenant_id, token_version, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (jti, user_id, tenant_id, token_version, now_str, expires_str),
            )
            conn.commit()

        access_token = create_access_token(
            user_id=user_id,
            jti=jti,
            token_version=token_version,
            tenant_id=tenant_id,
            expires_delta=timedelta(minutes=60),
        )

        user_metadata = {
            "id": user_id,
            "email": email,
            "is_platform_admin": bool(is_platform_admin),
            "role": role,
            "tenant_id": tenant_id,
        }

        log_security_audit_event("login_success", "success", actor_user_id=user_id, tenant_id=tenant_id)
        logger.info(f"User {email} authenticated successfully.")
        return access_token, user_id, tenant_id, role, user_metadata

    def revoke_session(self, jti: str) -> None:
        """Revoke active auth session by JTI."""
        db_path = get_auth_db_path()
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "UPDATE auth_sessions SET revoked_at = ? WHERE jti = ?",
                (datetime.now(timezone.utc).isoformat(), jti),
            )
            conn.commit()
        log_security_audit_event("session_revoked", "success", target_id=jti)

    def validate_session(self, jti: str, user_id: str, token_version: int, tenant_id: Optional[str]) -> bool:
        """Validate session against active sessions in database."""
        db_path = get_auth_db_path()
        with sqlite3.connect(db_path) as conn:
            cursor = conn.execute(
                """
                SELECT user_id, tenant_id, token_version, expires_at, revoked_at
                FROM auth_sessions WHERE jti = ?
                """,
                (jti,),
            )
            row = cursor.fetchone()
            if not row:
                return False

            s_user_id, s_tenant_id, s_ver, expires_str, revoked_at = row
            if revoked_at is not None:
                return False
            if s_user_id != user_id or s_ver != token_version:
                return False
            if s_tenant_id != tenant_id:
                return False

            expires_at = datetime.fromisoformat(expires_str)
            if datetime.now(timezone.utc) > expires_at:
                return False

            # Verify user active
            cursor = conn.execute("SELECT is_active, token_version FROM users WHERE id = ?", (user_id,))
            u_row = cursor.fetchone()
            if not u_row or not u_row[0] or u_row[1] != token_version:
                return False

            if tenant_id:
                # Verify tenant and membership active
                cursor = conn.execute("SELECT is_active FROM tenants WHERE id = ?", (tenant_id,))
                t_row = cursor.fetchone()
                if not t_row or not t_row[0]:
                    return False

                cursor = conn.execute(
                    "SELECT is_active FROM memberships WHERE user_id = ? AND tenant_id = ? AND is_active = 1",
                    (user_id, tenant_id),
                )
                if not cursor.fetchone():
                    return False

        return True
