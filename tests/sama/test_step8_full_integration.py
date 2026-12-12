# -*- coding: utf-8 -*-
"""
tests/sama/test_step8_full_integration.py
=========================================
End-to-end integration test verifying all 3 team members connected together:
  - Member 1 (CV Inspector): POST /v1/vision/inspect (with base64 heatmaps)
  - Member 2 (TS + SQLite):  POST /v1/demo/seed, GET /v1/lines/LINE-1/quality
  - Member 3 (NLP/RAG/Agent): GET /v1/overview, GET /v1/dossier, POST /v1/nlp/analyze,
                              POST /v1/rag/search, POST /v1/investigations, /review, /export PDF
  - Next.js Frontend & Launcher: frontend/web/ + run_project.py
"""

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from backend.api.app import app


def test_nextjs_frontend_and_launcher_present():
    for rel in (
        "frontend/web/package.json",
        "frontend/web/src/app/page.tsx",
        "frontend/web/src/components/ScreensPart1.tsx",
        "frontend/web/src/components/ScreensPart2.tsx",
        "frontend/web/src/components/QualityChart.tsx",
        "run_project.py",
    ):
        assert Path(rel).exists(), f"Missing {rel}"
    compile(Path("run_project.py").read_text(encoding="utf-8"), "run_project.py", "exec")


def test_full_three_member_api_integration():
    client = TestClient(app)

    # 1. Health & Overview
    r_health = client.get("/v1/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    # 2. Member 2: Seed SQLite Evidence Store & query Quality Timeline
    r_seed = client.post("/v1/demo/seed", headers={"X-Tenant-ID": "tenant_demo"})
    assert r_seed.status_code == 200

    r_qual = client.get("/v1/lines/LINE-1/quality", headers={"X-Tenant-ID": "tenant_demo"})
    assert r_qual.status_code == 200
    assert len(r_qual.json()["points"]) > 0

    r_ov = client.get("/v1/overview", headers={"X-Tenant-ID": "tenant_demo"})
    assert r_ov.status_code == 200
    assert r_ov.json()["db_quality_events"] > 0

    # 3. Member 1: CV Inspector endpoint on a synthetic PNG
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), color=(120, 140, 160)).save(buf, format="PNG")
    r_cv = client.post(
        "/v1/vision/inspect",
        headers={"X-Tenant-ID": "tenant_demo"},
        data={"asset_id": "CAP-01", "batch_id": "BATCH-205", "threshold": "0.5", "corrected_label": "cap_tilted"},
        files={"file": ("test_bottle.png", buf.getvalue(), "image/png")},
    )
    assert r_cv.status_code == 200
    cv_json = r_cv.json()
    assert cv_json["evidence_id"].startswith("EV-IMG-CAP-01-")
    assert cv_json["heatmap_b64"].startswith("data:image/png;base64,")
    assert cv_json["gradcam_b64"].startswith("data:image/png;base64,")
    assert cv_json["final_defect_label"] == "cap_tilted"

    # 4. Member 3: Dossier + NLP Workbench + RAG Search
    r_dos = client.get("/v1/dossier?asset_id=CAP-01", headers={"X-Tenant-ID": "tenant_demo"})
    assert r_dos.status_code == 200
    assert r_dos.json()["join_status"]["join_ok"] is True

    r_nlp = client.post(
        "/v1/nlp/analyze",
        json={"text": "makina Capper 1 feeha ghata mayel 65 °C"},
    )
    assert r_nlp.status_code == 200
    assert r_nlp.json()["linked_asset_id"] == "CAP-01"

    r_oov = client.post("/v1/nlp/analyze", json={"text": "hgchdsbjdksmnjfnhuids"})
    assert r_oov.status_code == 200
    assert r_oov.json()["predicted_cause"] == "other (no known keywords)"

    r_rag = client.post(
        "/v1/rag/search",
        headers={"X-Tenant-ID": "tenant_demo"},
        json={"query": "انحشار ماكينة الملصقات", "top_k": 2},
    )
    assert r_rag.status_code == 200
    assert len(r_rag.json()["hits"]) >= 1

    # 5. Investigation Agent -> Review -> PDF Export
    r_inv = client.post(
        "/v1/investigations",
        json={"question": "Why did Capper 1 rejects rise?", "tenant_id": "tenant_demo", "asset_id": "CAP-01"},
    )
    assert r_inv.status_code == 200
    inv_id = r_inv.json()["id"]
    assert r_inv.json()["status"] == "completed"

    r_rev = client.post(
        f"/v1/investigations/{inv_id}/review",
        json={"decision": "approved", "reviewer": "Eng. Sama"},
    )
    assert r_rev.status_code == 200
    assert r_rev.json()["human_review"] == "approved"

    r_pdf = client.get(f"/v1/investigations/{inv_id}/export")
    assert r_pdf.status_code == 200
    assert r_pdf.content.startswith(b"%PDF")
