"""Tests for self-service signup, document listing, document deletion, and cache stats."""

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.main import app


def _pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    doc.new_page().insert_text((50, 50), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_signup_list_and_delete_documents(tmp_path, monkeypatch):
    monkeypatch.setenv("CITEGUARD_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("JWT_SECRET_KEY", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")

    try:
        with TestClient(app) as client:
            # 1. Self-service signup creates workspace + user + token
            r_signup = client.post(
                "/auth/signup",
                json={
                    "email": "alice_self@example.com",
                    "password": "SelfServicePass12345!",
                    "workspace_name": "Alice Docs",
                },
            )
            assert r_signup.status_code == 200, r_signup.text
            tok = r_signup.json()["access_token"]
            headers = {"Authorization": f"Bearer {tok}"}

            # Duplicate signup rejected
            r_dup = client.post(
                "/auth/signup",
                json={"email": "alice_self@example.com", "password": "SelfServicePass12345!"},
            )
            assert r_dup.status_code == 400

            # 2. Empty document list initially
            r_list0 = client.get("/documents", headers=headers)
            assert r_list0.status_code == 200
            assert r_list0.json()["total_documents"] == 0

            # 3. Upload two PDFs
            r_up1 = client.post(
                "/ingest",
                headers=headers,
                files={"files": ("policy_a.pdf", _pdf_bytes("Policy A: Retention is 30 days."), "application/pdf")},
            )
            assert r_up1.status_code == 200

            r_up2 = client.post(
                "/ingest",
                headers=headers,
                files={"files": ("policy_b.pdf", _pdf_bytes("Policy B: SLA is 99.95%."), "application/pdf")},
            )
            assert r_up2.status_code == 200

            r_list2 = client.get("/documents", headers=headers)
            assert r_list2.status_code == 200
            body2 = r_list2.json()
            assert body2["total_documents"] == 2
            assert [d["filename"] for d in body2["documents"]] == ["policy_a.pdf", "policy_b.pdf"]
            assert all(d["indexed"] for d in body2["documents"])

            # 4. Delete policy_a.pdf -> policy_b.pdf remains indexed
            r_del1 = client.delete("/documents/policy_a.pdf", headers=headers)
            assert r_del1.status_code == 200
            assert r_del1.json()["remaining_documents"] == 1
            assert r_del1.json()["total_chunks"] >= 1

            # 5. Delete last PDF policy_b.pdf -> 0 docs, /query returns 503
            r_del2 = client.delete("/documents/policy_b.pdf", headers=headers)
            assert r_del2.status_code == 200
            assert r_del2.json()["remaining_documents"] == 0

            r_q_empty = client.post("/query", headers=headers, json={"query": "What is the SLA?"})
            assert r_q_empty.status_code == 503

            # 6. Cache stats endpoint returns real stats fields
            r_stats = client.get("/cache/stats", headers=headers)
            assert r_stats.status_code == 200
            assert "total_entries" in r_stats.json()
    finally:
        # Reset module-level singleton shutdown flag for subsequent tests using TestClient(app) without lifespan
        app.state.shutting_down = False
