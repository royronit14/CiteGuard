"""
Dependency Injection for CiteGuard API Endpoints.

Provides pipeline instances and authentication/authorization dependencies.
"""

import sqlite3
import jwt
import logging
from functools import lru_cache
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from app.pipeline.orchestrator import CiteGuardPipeline
from app.retrieval.service import RetrievalService
from app.cache.semantic_cache import SemanticCache
from app.auth.db import get_auth_db_path
from app.auth.security import decode_access_token
from app.auth.service import AuthService, get_tenant_retrieval_service, get_tenant_semantic_cache

logger = logging.getLogger(__name__)

security_scheme = HTTPBearer(auto_error=True)


# Global pipeline instance (deprecated for multi-tenant, kept for fallback/health)
_pipeline: Optional[CiteGuardPipeline] = None


def get_pipeline() -> Optional[CiteGuardPipeline]:
    """Get global pipeline instance (legacy fallback)."""
    global _pipeline
    if _pipeline is None:
        try:
            _pipeline = CiteGuardPipeline()
        except Exception as e:
            logger.warning(f"Failed to initialize global pipeline: {e}")
            return None
    return _pipeline


def reset_pipeline() -> None:
    """Reset global pipeline instance."""
    global _pipeline
    _pipeline = None


@lru_cache(maxsize=1)
def get_test_pipeline() -> CiteGuardPipeline:
    return CiteGuardPipeline()


def set_pipeline_instance(pipeline: CiteGuardPipeline) -> None:
    global _pipeline
    _pipeline = pipeline


# Auth & authorization dependencies

def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security_scheme)) -> dict:
    """
    Validate JWT access token, check session in auth_sessions, and return user principal dict.
    """
    token = credentials.credentials
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )

    try:
        payload = decode_access_token(token)
        user_id: str = payload.get("sub")
        jti: str = payload.get("jti")
        token_version: int = payload.get("ver")
        tenant_id: Optional[str] = payload.get("tenant_id")

        if not user_id or not jti or token_version is None:
            raise credentials_exception

        auth_service = AuthService()
        if not auth_service.validate_session(jti, user_id, token_version, tenant_id):
            raise credentials_exception

        # Fetch user & membership details from DB
        db_path = get_auth_db_path()
        with sqlite3.connect(db_path) as conn:
            cursor = conn.execute(
                "SELECT email, is_platform_admin, is_active FROM users WHERE id = ?",
                (user_id,),
            )
            user_row = cursor.fetchone()
            if not user_row or not user_row[2]:
                raise credentials_exception

            email, is_platform_admin, is_active = user_row
            role = "platform_admin" if is_platform_admin else "tenant_member"

            if not is_platform_admin and tenant_id:
                cursor = conn.execute(
                    "SELECT role FROM memberships WHERE user_id = ? AND tenant_id = ? AND is_active = 1",
                    (user_id, tenant_id),
                )
                m_row = cursor.fetchone()
                if not m_row:
                    raise credentials_exception
                role = m_row[0]

        return {
            "user_id": user_id,
            "email": email,
            "is_platform_admin": bool(is_platform_admin),
            "role": role,
            "tenant_id": tenant_id,
            "jti": jti,
        }

    except jwt.PyJWTError:
        raise credentials_exception
    except Exception as e:
        logger.error(f"Authentication error: {e}")
        raise credentials_exception


def require_platform_admin(current_user: dict = Depends(get_current_user)) -> dict:
    """Require platform administrator role."""
    if not current_user.get("is_platform_admin"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Operation restricted to platform administrators.",
        )
    return current_user


def require_tenant_admin(current_user: dict = Depends(get_current_user)) -> dict:
    """Require tenant administrator role for the user's workspace."""
    if current_user.get("is_platform_admin"):
        # Platform admins don't have tenant context by default
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Platform administrators cannot perform tenant-level data operations directly.",
        )
    if current_user.get("role") != "tenant_admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Operation restricted to tenant administrators.",
        )
    return current_user


def require_tenant_member(current_user: dict = Depends(get_current_user)) -> dict:
    """Require tenant member or tenant admin role."""
    if current_user.get("is_platform_admin"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Platform administrators cannot perform tenant-level data operations directly.",
        )
    if current_user.get("role") not in ("tenant_admin", "tenant_member"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Workspace membership required.",
        )
    return current_user


def get_tenant_pipeline(current_user: dict = Depends(require_tenant_member)) -> CiteGuardPipeline:
    """
    Construct or retrieve tenant-scoped CiteGuardPipeline instance.
    """
    tenant_id = current_user.get("tenant_id")
    if not tenant_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Tenant context missing from user session.",
        )

    retrieval_service = get_tenant_retrieval_service(tenant_id)
    semantic_cache = get_tenant_semantic_cache(tenant_id)

    return CiteGuardPipeline(
        retrieval_service=retrieval_service,
        semantic_cache=semantic_cache,
    )
