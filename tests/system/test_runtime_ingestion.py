"""
SAT-04: PDF Ingestion and Retrieval System Tests.
"""

import os
import fitz
import pytest
from app.auth.service import AuthService


def test_pdf_ingestion_flow(api_client, system_run_dir):
    """Test generating a synthetic PDF, authenticating as tenant admin, and ingesting."""
    os.environ["CITEGUARD_DATA_ROOT"] = str(system_run_dir / "data")
    os.environ["JWT_SECRET_KEY"] = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

    auth_service = AuthService()
    try:
        auth_service.bootstrap_platform_admin("ingest_admin@citeguard.local", "SecureAdminPassword123!")
    except ValueError:
        pass

    # Create workspace and register tenant admin
    tenant_id, tenant_name, raw_token = auth_service.create_workspace("tenantadmin@ingest.com", "Ingest Corp", "admin")
    user_id, _ = auth_service.register_user(raw_token, "TenantAdminPassword123!")

    # Authenticate tenant admin
    token, _, _, role, meta = auth_service.authenticate_user("tenantadmin@ingest.com", "TenantAdminPassword123!")
    assert token is not None

    # Create a synthetic PDF fixture using PyMuPDF (fitz)
    pdf_path = system_run_dir / "test_policy.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), "Acme Cloud SLA Policy: The standard uptime SLA is 99.95% monthly uptime.")
    doc.save(str(pdf_path))
    doc.close()

    # Ingest PDF via POST /ingest
    with open(pdf_path, "rb") as f:
        files = {"files": ("test_policy.pdf", f, "application/pdf")}
        r = api_client.post(
            "/ingest",
            files=files,
            headers={"Authorization": f"Bearer {token}"}
        )
    assert r.status_code == 200, f"Ingestion failed: {r.text}"
    ingest_data = r.json()
    assert ingest_data["success"] is True
    assert ingest_data["total_chunks"] > 0


@pytest.mark.live
def test_pdf_query_flow_live(api_client, system_run_dir):
    """Test querying ingested document via POST /query (requires live GROQ_API_KEY)."""
    if not os.getenv("GROQ_API_KEY"):
        pytest.skip("GROQ_API_KEY not configured for live test")

    os.environ["CITEGUARD_DATA_ROOT"] = str(system_run_dir / "data")
    os.environ["JWT_SECRET_KEY"] = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

    auth_service = AuthService()
    try:
        auth_service.bootstrap_platform_admin("ingest_admin@citeguard.local", "SecureAdminPassword123!")
    except ValueError:
        pass

    token, _, _, _, _ = auth_service.authenticate_user("tenantadmin@ingest.com", "TenantAdminPassword123!")
    r = api_client.post(
        "/query",
        json={"query": "What is the standard monthly uptime SLA?", "mode": "naive", "use_cache": True},
        headers={"Authorization": f"Bearer {token}"},
        timeout=30.0,
    )
    assert r.status_code == 200, f"Live query failed: {r.text}"
    data = r.json()
    assert data["response"]["is_supported"] is True
    assert len(data["response"]["citations"]) >= 1
    assert data["generation_ms"] > 0 and data["generation_ms"] < 60000
