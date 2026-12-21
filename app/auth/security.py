"""
Security Utilities: Password Hashing (Argon2id) and JWT Management (HS256).
"""

import os
import secrets
import jwt
from datetime import datetime, timedelta, timezone
from typing import Optional, Any
from pwdlib import PasswordHash

from app.config import get_settings

# Initialize recommended password hasher (Argon2id)
password_hash_engine = PasswordHash.recommended()


def hash_password(password: str) -> str:
    """Hash password using Argon2id."""
    if not password or len(password) < 15 or len(password) > 128:
        raise ValueError("Password must be between 15 and 128 characters long.")
    return password_hash_engine.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify password against hash."""
    return password_hash_engine.verify(plain_password, hashed_password)


def dummy_verify_password() -> None:
    """Perform dummy password verification to mitigate timing attacks on nonexistent accounts."""
    try:
        password_hash_engine.verify("dummy_password_123456789", "$argon2id$v=19$m=65536,t=3,p=4$dummy$dummy")
    except Exception:
        pass


def get_jwt_secret() -> str:
    """Get validated JWT secret from environment configuration."""
    settings = get_settings()
    secret = os.getenv("JWT_SECRET_KEY", "")
    if not secret or len(secret) < 32 or secret in ("change_me", "secret", "default_secret"):
        raise ValueError(
            "JWT_SECRET_KEY environment variable is not set or is insecure. "
            "A secure secret (at least 32 random bytes) must be configured."
        )
    return secret


def create_access_token(
    user_id: str,
    jti: str,
    token_version: int,
    tenant_id: Optional[str] = None,
    expires_delta: Optional[timedelta] = None,
) -> str:
    """
    Create signed JWT access token (HS256).
    """
    secret = get_jwt_secret()
    now = datetime.now(timezone.utc)

    expire = now + (expires_delta or timedelta(minutes=60))

    payload = {
        "sub": user_id,
        "jti": jti,
        "iss": "citeguard-auth",
        "aud": "citeguard-api",
        "iat": now,
        "nbf": now,
        "exp": expire,
        "ver": token_version,
        "type": "access",
    }
    if tenant_id:
        payload["tenant_id"] = tenant_id

    encoded_jwt = jwt.encode(payload, secret, algorithm="HS256")
    return encoded_jwt


def decode_access_token(token: str) -> dict[str, Any]:
    """
    Decode and validate JWT access token.
    Raises jwt.PyJWTError on failure.
    """
    secret = get_jwt_secret()
    payload = jwt.decode(
        token,
        secret,
        algorithms=["HS256"],
        issuer="citeguard-auth",
        audience="citeguard-api",
        options={"require": ["sub", "jti", "exp", "iat", "ver", "type"]},
    )
    if payload.get("type") != "access":
        raise jwt.InvalidTokenError("Invalid token type")
    return payload
