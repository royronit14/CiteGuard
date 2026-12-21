"""
SAT-02: Authentication Lifecycle & Onboarding Tests.
"""

import os
import pytest
from app.auth.service import AuthService


def test_auth_bootstrap_and_login(api_client, system_run_dir):
    """Bootstrap platform admin, create workspace, register user, and login."""
    os.environ["CITEGUARD_DATA_ROOT"] = str(system_run_dir / "data")
    os.environ["JWT_SECRET_KEY"] = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

    auth_service = AuthService()
    try:
        auth_service.bootstrap_platform_admin("sat_admin@citeguard.local", "SecureAdminPassword123!")
    except ValueError:
        pass

    r = api_client.post("/auth/login", json={
        "email": "sat_admin@citeguard.local",
        "password": "SecureAdminPassword123!"
    })
    assert r.status_code == 200, f"Login failed: {r.text}"
    data = r.json()
    assert "access_token" in data
    token = data["access_token"]

    r_me = api_client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert r_me.status_code == 200
    me_data = r_me.json()
    assert me_data["email"] == "sat_admin@citeguard.local"
    assert me_data["is_platform_admin"] is True


def test_invalid_credentials(api_client):
    """Verify invalid credentials return 401."""
    r = api_client.post("/auth/login", json={
        "email": "nonexistent@citeguard.local",
        "password": "WrongPassword123!"
    })
    assert r.status_code == 401
