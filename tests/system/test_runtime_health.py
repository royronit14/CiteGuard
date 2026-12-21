"""
SAT-01: Application Startup and Readiness Tests.
"""

import pytest


def test_health_endpoint(api_client):
    """Verify /health returns status ok."""
    r = api_client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_liveness_endpoint(api_client):
    """Verify /healthz returns status alive."""
    r = api_client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "alive"}


def test_readiness_endpoint(api_client):
    """Verify /readyz returns status ready."""
    r = api_client.get("/readyz")
    assert r.status_code == 200
    assert r.json() == {"status": "ready"}


def test_version_endpoint(api_client):
    """Verify /version returns valid version info."""
    r = api_client.get("/version")
    assert r.status_code == 200
    data = r.json()
    assert data["name"] == "CiteGuard"
    assert data["version"] == "1.0.0"
