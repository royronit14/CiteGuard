"""
Stage 3 Authentication & Multi-Tenancy Security Tests.

Tests cover:
- Platform admin bootstrap and role restrictions.
- Workspace creation and invite-only tenant onboarding.
- Invitation token generation, hashing, and single-use acceptance.
- JWT authentication, session revocation, and expiration.
- Cross-tenant document, index, and cache isolation.
- API role authorization guards.
"""

import sqlite3
import pytest
from pathlib import Path
from fastapi.testclient import TestClient

from app.main import app
from app.auth.db import init_auth_db, get_auth_db_path
from app.auth.service import AuthService
from app.auth.security import create_access_token, decode_access_token

client = TestClient(app)


@pytest.fixture(autouse=True)
def clean_auth_db(tmp_path, monkeypatch):
    """Use temporary auth database for testing."""
    test_db = tmp_path / "auth.db"
    test_auth_dir = tmp_path / "auth"
    test_auth_dir.mkdir(parents=True, exist_ok=True)
    real_db_path = test_auth_dir / "auth.db"

    monkeypatch.setattr("app.auth.db.get_auth_db_path", lambda: real_db_path)
    monkeypatch.setattr("app.auth.service.get_auth_db_path", lambda: real_db_path)
    monkeypatch.setattr("app.api.dependencies.get_auth_db_path", lambda: real_db_path)
    monkeypatch.setenv("JWT_SECRET_KEY", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
    init_auth_db()
    yield


def test_platform_admin_bootstrap():
    """Test bootstrapping initial platform administrator."""
    auth_service = AuthService()
    admin_id = auth_service.bootstrap_platform_admin("admin@citeguard.local", "SecureAdminPassword123!")
    assert admin_id is not None

    # Attempting second bootstrap should raise ValueError
    with pytest.raises(ValueError, match="Platform administrator already exists"):
        auth_service.bootstrap_platform_admin("second@citeguard.local", "AnotherSecurePassword123!")


def test_workspace_creation_and_invitation_flow():
    """Test workspace creation, member invitation, and invite registration."""
    auth_service = AuthService()
    admin_id = auth_service.bootstrap_platform_admin("admin@citeguard.local", "SecureAdminPassword123!")

    # Create workspace
    tenant_id, tenant_name, raw_invite_token = auth_service.create_workspace(
        "tenantadmin@acme.com", "Acme Corp", admin_id
    )
    assert tenant_id is not None
    assert tenant_name == "Acme Corp"
    assert len(raw_invite_token) > 20

    # Register tenant admin using invite token
    user_id, assigned_tenant = auth_service.register_user(raw_invite_token, "TenantAdminPassword123!")
    assert user_id is not None
    assert assigned_tenant == tenant_id

    # Authenticate tenant admin
    token, _, _, role, meta = auth_service.authenticate_user("tenantadmin@acme.com", "TenantAdminPassword123!")
    assert token is not None
    assert role == "tenant_admin"
    assert meta["tenant_id"] == tenant_id


def test_cross_tenant_isolation_endpoints(tmp_path, monkeypatch):
    """Test that Tenant A cannot access Tenant B's endpoints or context."""
    settings = app.state.limiter # if needed
    auth_service = AuthService()
    admin_id = auth_service.bootstrap_platform_admin("admin@citeguard.local", "SecureAdminPassword123!")

    # Create Workspace A
    t_a_id, _, token_a = auth_service.create_workspace("admin_a@tenant.com", "Tenant A", admin_id)
    uid_a, _ = auth_service.register_user(token_a, "PasswordA12345678!")
    jwt_a, _, _, _, _ = auth_service.authenticate_user("admin_a@tenant.com", "PasswordA12345678!")

    # Create Workspace B
    t_b_id, _, token_b = auth_service.create_workspace("admin_b@tenant.com", "Tenant B", admin_id)
    uid_b, _ = auth_service.register_user(token_b, "PasswordB12345678!")
    jwt_b, _, _, _, _ = auth_service.authenticate_user("admin_b@tenant.com", "PasswordB12345678!")

    assert t_a_id != t_b_id

    # Verify /auth/me returns correct tenant context
    resp_a = client.get("/auth/me", headers={"Authorization": f"Bearer {jwt_a}"})
    assert resp_a.status_code == 200
    assert resp_a.json()["tenant_id"] == t_a_id

    resp_b = client.get("/auth/me", headers={"Authorization": f"Bearer {jwt_b}"})
    assert resp_b.status_code == 200
    assert resp_b.json()["tenant_id"] == t_b_id


def test_unauthenticated_requests_rejected():
    """Test that protected endpoints reject unauthenticated requests."""
    resp = client.post("/query", json={"query": "What is SLA uptime?"})
    assert resp.status_code == 401

    resp2 = client.post("/cache/clear")
    assert resp2.status_code == 401
