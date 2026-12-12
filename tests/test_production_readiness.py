from fastapi.testclient import TestClient

from backend.agent.tools import (
    detect_changepoints_live,
    get_metric_window_live,
    inspect_images_live,
)
from backend.api.app import app


def test_mock_fallbacks_disabled_when_flag_false(monkeypatch):
    monkeypatch.setenv("FM_ALLOW_MOCKS", "false")

    met = get_metric_window_live("tenant_demo", "UNKNOWN-99", "2026-10-01T14:00:00Z", "2026-10-01T16:00:00Z")
    assert met["found"] is False
    assert met["link_quality"] == "mismatched"

    cp = detect_changepoints_live("tenant_unknown", "NO-SUCH-ASSET", "2026-10-01T14:00:00Z", "2026-10-01T16:00:00Z")
    assert cp["found"] is False
    assert cp["changepoints"] == []

    imgs = inspect_images_live("tenant_unknown", "NO-SUCH-ASSET", "BATCH-NONE")
    assert imgs == []


def test_jwt_auth_rbac_and_tenant_binding(monkeypatch):
    monkeypatch.setenv("FM_REQUIRE_AUTH", "true")
    monkeypatch.setenv("FM_JWT_SECRET", "unit-test-secret-key")
    client = TestClient(app)

    # Unauthenticated request must fail with 401
    r_unauth = client.get("/v1/overview")
    assert r_unauth.status_code == 401

    # Login as operator -> receives Bearer token bound to tenant_demo
    r_op = client.post("/v1/auth/login", json={"username": "operator1", "password": "operator123"})
    assert r_op.status_code == 200
    op_tok = r_op.json()["access_token"]
    op_headers = {"Authorization": f"Bearer {op_tok}", "X-Tenant-ID": "spoofed_tenant"}

    # Token-bound tenant overrides X-Tenant-ID spoofing
    r_ov = client.get("/v1/overview", headers=op_headers)
    assert r_ov.status_code == 200
    assert r_ov.json()["tenant_id"] == "tenant_demo"

    # Create investigation as operator
    r_inv = client.post(
        "/v1/investigations",
        headers=op_headers,
        json={"question": "Why did Capper 1 rejects rise?", "tenant_id": "spoofed_tenant"},
    )
    assert r_inv.status_code == 200
    inv_id = r_inv.json()["id"]
    assert r_inv.json()["tenant_id"] == "tenant_demo"

    # Operator cannot approve/override investigation (RBAC -> 403)
    r_rev_op = client.post(
        f"/v1/investigations/{inv_id}/review",
        headers=op_headers,
        json={"decision": "approved", "reviewer": "operator1"},
    )
    assert r_rev_op.status_code == 403

    # Engineer CAN approve investigation (200)
    r_eng = client.post("/v1/auth/login", json={"username": "engineer1", "password": "engineer123"})
    assert r_eng.status_code == 200
    eng_headers = {"Authorization": f"Bearer {r_eng.json()['access_token']}"}
    r_rev_eng = client.post(
        f"/v1/investigations/{inv_id}/review",
        headers=eng_headers,
        json={"decision": "approved", "reviewer": "Eng. Sama"},
    )
    assert r_rev_eng.status_code == 200
    assert r_rev_eng.json()["human_review"] == "approved"


def test_health_reports_production_flags(monkeypatch):
    monkeypatch.setenv("FM_ALLOW_MOCKS", "false")
    monkeypatch.setenv("FM_REQUIRE_AUTH", "true")
    monkeypatch.setenv("FM_PLANT_ATTRIBUTION", "Plant-Cairo-Line1")
    client = TestClient(app)
    r = client.get("/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["allow_mocks"] is False
    assert body["require_auth"] is True
    assert body["attribution"] == "Plant-Cairo-Line1"
    assert "cv_models_loaded" in body
