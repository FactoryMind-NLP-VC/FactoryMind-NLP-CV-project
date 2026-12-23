# -*- coding: utf-8 -*-
"""
backend/api/app.py
==================
FactoryMind v2 — Unified FastAPI Gateway connecting all 3 team members
and serving the Next.js frontend:
  - Health & Overview: GET /v1/health, GET /v1/overview
  - Member 1 (CV):     POST /v1/vision/inspect (returns base64 CLAHE/Heatmap/Grad-CAM)
  - Member 2 (TS/DB):  POST /v1/demo/seed, POST /v1/uploads, POST /v1/ingestions,
                       GET /v1/ingestions/{id}/flags, GET /v1/lines/{line_id}/quality,
                       GET /v1/investigations/{iid}/reject-rates
  - Member 3 (NLP/RAG/Agent):
                       GET /v1/dossier, POST /v1/nlp/analyze, POST /v1/rag/search,
                       POST /v1/investigations, GET /v1/investigations,
                       POST /v1/investigations/{inv_id}/review,
                       GET /v1/investigations/{inv_id}/export
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend.api.auth import (
    AuthUser,
    authenticate_user,
    create_access_token,
    get_optional_user,
    require_auth_enabled,
    require_roles,
)
from backend.contracts import Investigation
from backend.evidence.schema import connect
from backend.ingestion import analytics, ingest
from backend.nlp.corpus import SOPS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAX_BYTES = 50 * 1024 * 1024

def _cors_origins() -> List[str]:
    raw = os.getenv(
        "FM_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:3001,http://127.0.0.1:3001",
    )
    return [o.strip() for o in raw.split(",") if o.strip()]


app = FastAPI(title="FactoryMind v2 — Unified Multimodal API (Members 1, 2 & 3)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

INVESTIGATIONS: Dict[str, Investigation] = {}
_CV_SERVICE: Any = None
_NLP_CACHE: Dict[str, Any] = {}
_RAG_INDEX: Any = None


def get_conn():
    conn = connect()
    try:
        yield conn
    finally:
        conn.close()


def get_tenant(
    x_tenant_id: Optional[str] = Header(default="tenant_demo"),
    user: Optional[AuthUser] = Depends(get_optional_user),
) -> str:
    if user is not None:
        return user.tenant_id
    tid = (x_tenant_id or "tenant_demo").strip()
    if not tid:
        raise HTTPException(400, "X-Tenant-ID required")
    return tid


def get_cv_service():
    global _CV_SERVICE
    if _CV_SERVICE is None:
        from backend.cv.inference import CVInspectorService

        _CV_SERVICE = CVInspectorService()
    return _CV_SERVICE


def _get_nlp_models():
    if "clf" not in _NLP_CACHE:
        from backend.nlp.classify.ticket_classifier import train_baseline_classifier
        from backend.nlp.corpus import generate_bilingual_corpus

        _, tickets = generate_bilingual_corpus(n_tickets=240, seed=42)
        vec, clf, metrics = train_baseline_classifier(tickets)
        _NLP_CACHE["vec"] = vec
        _NLP_CACHE["clf"] = clf
        _NLP_CACHE["metrics"] = metrics
    return _NLP_CACHE["vec"], _NLP_CACHE["clf"], _NLP_CACHE["metrics"]


def _get_rag_index():
    global _RAG_INDEX
    if _RAG_INDEX is None:
        from backend.rag.index import HybridDocumentIndex

        idx = HybridDocumentIndex(use_dense=False)
        idx.build(SOPS)
        _RAG_INDEX = idx
    return _RAG_INDEX


def _rgb_to_data_url(rgb_arr: Any) -> Optional[str]:
    if rgb_arr is None:
        return None
    from PIL import Image

    img = Image.fromarray(rgb_arr.astype("uint8"))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class LoginRequest(BaseModel):
    username: str
    password: str


@app.post("/v1/auth/login")
def login(req: LoginRequest):
    user = authenticate_user(req.username, req.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid username or password")
    token = create_access_token(user)
    return {"access_token": token, "token_type": "bearer", "user": user.model_dump()}


@app.get("/v1/auth/me")
def auth_me(user: Optional[AuthUser] = Depends(get_optional_user)):
    if user is None:
        return {"authenticated": False, "require_auth": require_auth_enabled(), "user": None}
    return {"authenticated": True, "require_auth": require_auth_enabled(), "user": user.model_dump()}


@app.get("/v1/health")
def health():
    from backend.agent.tools import allow_mocks

    pc_ready = (PROJECT_ROOT / "models" / "cv" / "patchcore" / "memory_bank.pt").exists()
    cls_ready = (PROJECT_ROOT / "models" / "cv" / "classifier" / "efficientnet_b0.pt").exists()
    return {
        "status": "ok",
        "allow_mocks": allow_mocks(),
        "require_auth": require_auth_enabled(),
        "attribution": os.getenv("FM_PLANT_ATTRIBUTION", "FactoryMind v2 (simulated)"),
        "cv_models_loaded": {
            "patchcore": pc_ready,
            "efficientnet_b0": cls_ready,
        },
        "cv_model_status": "verified_checkpoints_ready" if (pc_ready and cls_ready) else "untrained_placeholder_fallback",
        "modules": {
            "member1_cv": "connected",
            "member2_ts_db": "connected",
            "member3_nlp_rag_agent": "connected",
        },
    }


@app.get("/v1/overview")
def overview(tenant_id: str = Depends(get_tenant), conn=Depends(get_conn)):
    qe_count = conn.execute(
        "SELECT COUNT(*) AS c FROM quality_event WHERE tenant_id=?", (tenant_id,)
    ).fetchone()["c"]
    inc_count = conn.execute(
        "SELECT COUNT(*) AS c FROM investigation WHERE tenant_id=?", (tenant_id,)
    ).fetchone()["c"]

    m3_bench: Dict[str, Any] = {}
    m3_path = PROJECT_ROOT / "outputs_m3" / "member3_benchmark_report.json"
    if m3_path.exists():
        try:
            m3_bench = json.loads(m3_path.read_text(encoding="utf-8"))
        except Exception:
            m3_bench = {}

    model_rows: List[Dict[str, str]] = []
    cmp_path = PROJECT_ROOT / "outputs_p3" / "model_comparison_table.csv"
    if cmp_path.exists():
        try:
            with cmp_path.open("r", encoding="utf-8") as fh:
                model_rows = list(csv.DictReader(fh))
        except Exception:
            model_rows = []

    cv_history_count = 0
    try:
        from backend.cv.inference import load_image_evidence_history

        cv_history_count = len(load_image_evidence_history())
    except Exception:
        cv_history_count = 0

    return {
        "tenant_id": tenant_id,
        "db_quality_events": int(qe_count),
        "db_injected_incidents": int(inc_count),
        "agent_investigations_session": len(INVESTIGATIONS),
        "cv_saved_evidence_count": cv_history_count,
        "sops_indexed": len(SOPS),
        "member3_benchmarks": m3_bench,
        "nlp_model_comparison": model_rows,
    }


# ── Member 2: Demo Seeder, Data Intake & Quality Timeline ────────────────────
def seed_demo_timeline(conn, tenant_id: str = "tenant_demo", line_id: str = "LINE-1") -> Dict[str, Any]:
    existing = conn.execute(
        "SELECT COUNT(*) AS c FROM quality_event WHERE tenant_id=? AND line_id=?",
        (tenant_id, line_id),
    ).fetchone()["c"]
    if existing and int(existing) > 0:
        return {"seeded": False, "rows_existing": int(existing), "tenant_id": tenant_id, "line_id": line_id}

    from backend.ts.synth_timeline import generate_timeline

    df, incidents = generate_timeline(days=21, interval_min=30, seed=42, tenant_id=tenant_id, line_id=line_id, asset_id="CAP-01")
    rows = [
        (
            tenant_id,
            line_id,
            str(r["asset_id"]),
            str(r["batch_id"]),
            r["timestamp_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"),
            r["timestamp_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ok",
            str(r["sku"]),
            str(r["shift"]),
            int(r["produced"]),
            int(r["rejected"]),
            "exact_timestamp",
        )
        for _, r in df.iterrows()
    ]
    conn.executemany(
        """
        INSERT OR IGNORE INTO quality_event
          (tenant_id, line_id, asset_id, batch_id, timestamp_utc, timestamp_raw,
           ts_flag, sku, shift, produced, rejected, join_quality)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        rows,
    )
    for _, inc in incidents.iterrows():
        conn.execute(
            """
            INSERT OR IGNORE INTO investigation
              (investigation_id, tenant_id, line_id, title, window_start, window_end, cause_family)
            VALUES (?,?,?,?,?,?,?)
            """,
            (
                str(inc["incident_id"]),
                tenant_id,
                line_id,
                f"Injected {inc['cause']}",
                inc["start_ts"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                inc["end_ts"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                str(inc["cause"]),
            ),
        )
    conn.commit()
    return {"seeded": True, "rows_inserted": len(rows), "incidents": len(incidents), "tenant_id": tenant_id, "line_id": line_id}


@app.post("/v1/demo/seed")
def api_seed_demo(line_id: str = "LINE-1", tenant_id: str = Depends(get_tenant), conn=Depends(get_conn)):
    return seed_demo_timeline(conn, tenant_id=tenant_id, line_id=line_id)


@app.post("/v1/uploads")
async def create_upload(
    kind: str = Form(...),
    file: UploadFile = File(...),
    tenant_id: str = Depends(get_tenant),
    conn=Depends(get_conn),
):
    allowed_kinds = {
        "quality_events": (".csv",),
        "signals": (".csv",),
        "image_zip": (".zip",),
        "sop_pdf": (".pdf",),
    }
    if kind not in allowed_kinds:
        raise HTTPException(422, f"kind must be one of {sorted(allowed_kinds)}")
    fname = (file.filename or "").lower()
    ext = Path(fname).suffix
    if ext not in allowed_kinds[kind]:
        raise HTTPException(422, f"Invalid file extension '{ext}' for kind='{kind}'")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "file too large")
    uid = f"UPL-{uuid.uuid4().hex[:10]}"
    d = os.getenv("FM_UPLOAD_DIR", "uploads")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{uid}{ext}")
    with open(path, "wb") as fh:
        fh.write(data)
    sha = hashlib.sha256(data).hexdigest()
    conn.execute(
        "INSERT INTO upload (upload_id,tenant_id,filename,kind,sha256,n_bytes,path) VALUES (?,?,?,?,?,?,?)",
        (uid, tenant_id, file.filename, kind, sha, len(data), path),
    )
    conn.commit()
    return dict(upload_id=uid, kind=kind, sha256=sha, bytes=len(data))


class IngestionIn(BaseModel):
    upload_id: str


@app.post("/v1/ingestions")
def create_ingestion(body: IngestionIn, tenant_id: str = Depends(get_tenant), conn=Depends(get_conn)):
    up = conn.execute(
        "SELECT * FROM upload WHERE upload_id=? AND tenant_id=?",
        (body.upload_id, tenant_id),
    ).fetchone()
    if up is None:
        raise HTTPException(404, "upload not found for this tenant")
    if up["kind"] == "sop_pdf":
        from backend.nlp.normalize_ar import extract_pdf_text

        pages = extract_pdf_text(Path(up["path"]))
        return {"upload_id": body.upload_id, "kind": "sop_pdf", "status": "done", "pages_extracted": len(pages)}
    if up["kind"] == "image_zip":
        import zipfile

        with zipfile.ZipFile(up["path"], "r") as zf:
            img_names = [n for n in zf.namelist() if n.lower().endswith((".png", ".jpg", ".jpeg"))]
        return {"upload_id": body.upload_id, "kind": "image_zip", "status": "done", "images_found": len(img_names)}
    try:
        return ingest.ingest_csv(conn, body.upload_id, tenant_id)
    except ingest.IngestError as e:
        raise HTTPException(422, str(e))


@app.get("/v1/ingestions/{ingestion_id}/flags")
def ingestion_flags(ingestion_id: str, tenant_id: str = Depends(get_tenant), conn=Depends(get_conn)):
    ok = conn.execute(
        "SELECT 1 FROM ingestion WHERE ingestion_id=? AND tenant_id=?",
        (ingestion_id, tenant_id),
    ).fetchone()
    if not ok:
        raise HTTPException(404, "ingestion not found")
    rows = conn.execute(
        "SELECT row_number, flag, detail FROM ingestion_flag WHERE ingestion_id=? ORDER BY row_number LIMIT 1000",
        (ingestion_id,),
    ).fetchall()
    return [dict(r) for r in rows]


@app.get("/v1/lines/{line_id}/quality")
def line_quality(
    line_id: str,
    bucket: str = "1h",
    t_from: Optional[str] = None,
    t_to: Optional[str] = None,
    sku: Optional[str] = None,
    conf: float = 0.95,
    baseline_buckets: Optional[int] = None,
    tenant_id: str = Depends(get_tenant),
    conn=Depends(get_conn),
):
    if bucket not in analytics.BUCKETS:
        raise HTTPException(422, f"bucket must be one of {list(analytics.BUCKETS)}")
    if not 0.5 <= conf < 1:
        raise HTTPException(422, "conf must be in [0.5, 1)")
    return analytics.quality_timeline(conn, tenant_id, line_id, bucket, t_from, t_to, sku, conf, baseline_buckets)


@app.get("/v1/investigations/{iid}/reject-rates")
def investigation_rates(
    iid: str,
    pre_hours: Optional[float] = None,
    post_hours: Optional[float] = None,
    tenant_id: str = Depends(get_tenant),
    conn=Depends(get_conn),
):
    r = conn.execute(
        "SELECT * FROM investigation WHERE investigation_id=? AND tenant_id=?",
        (iid, tenant_id),
    ).fetchone()
    if not r:
        raise HTTPException(404, "investigation not found")
    return analytics.compare_periods(
        conn, tenant_id, r["line_id"], r["window_start"], r["window_end"],
        pre_hours=pre_hours, post_hours=post_hours,
    )


# ── Member 1: Computer Vision Inspection Route ───────────────────────────────
@app.post("/v1/vision/inspect")
async def vision_inspect(
    file: UploadFile = File(...),
    asset_id: str = Form("CAP-01"),
    batch_id: str = Form("BATCH-205"),
    threshold: float = Form(0.5),
    operator_id: Optional[str] = Form(None),
    corrected_label: Optional[str] = Form(None),
    correction_notes: str = Form(""),
    save_evidence: bool = Form(True),
    tenant_id: str = Depends(get_tenant),
    _user: AuthUser = Depends(require_roles("operator", "engineer", "admin")),
):
    from PIL import Image
    from backend.cv.inference import build_image_evidence, save_image_evidence

    data = await file.read()
    svc = get_cv_service()
    pil_img = Image.open(io.BytesIO(data)).convert("RGB")
    res = svc.inspect_image(
        pil_img,
        filename=file.filename or "upload.jpg",
        threshold_override=threshold,
        raw_bytes=data,
        compute_gradcam=True,
    )
    ev = build_image_evidence(
        res,
        tenant_id=tenant_id,
        asset_id=asset_id,
        batch_id=batch_id,
        operator_id=operator_id or None,
        corrected_label=corrected_label or None,
        correction_notes=correction_notes,
    )
    saved_path = str(save_image_evidence(ev)) if save_evidence else None
    calibrated_thr = round(float(svc.default_threshold), 4)
    domain_mismatch = bool(res.anomaly_score > max(calibrated_thr * 1.5, 3.5))
    return {
        "evidence_id": ev.evidence_id,
        "filename": res.filename,
        "anomaly_score": round(float(res.anomaly_score), 4),
        "threshold": round(float(res.threshold), 4),
        "calibrated_threshold": calibrated_thr,
        "is_anomalous": bool(res.is_anomalous),
        "predicted_defect": res.predicted_defect,
        "final_defect_label": ev.metadata.get("final_defect_label", res.predicted_defect),
        "classifier_domain": "mvtec_ad_bottle_tile_9class",
        "domain_mismatch": domain_mismatch,
        "domain_note": (
            f"Out-of-domain warning: anomaly score is far above calibrated baseline ({calibrated_thr}), or image differs from the {len(svc.class_names)} MVTec AD classes."
            if domain_mismatch
            else f"EfficientNet-B0 is scoped to {len(svc.class_names)} MVTec AD bottle & tile classes ({', '.join(svc.class_names)})."
        ),
        "operator_corrected": bool(ev.metadata.get("operator_corrected", False)),
        "operator_id": ev.metadata.get("operator_id"),
        "class_probabilities": {k: round(float(v), 4) for k, v in res.class_probabilities.items()},
        "model_version": res.model_version,
        "link_quality": ev.link_quality,
        "saved_path": saved_path,
        "preprocessed_b64": _rgb_to_data_url(res.rgb_preprocessed),
        "heatmap_b64": _rgb_to_data_url(res.heatmap_overlay),
        "gradcam_b64": _rgb_to_data_url(res.gradcam_overlay),
    }


# ── Member 3: Dossier, NLP Workbench, Hybrid RAG & Investigation Agent ───────
@app.get("/v1/dossier")
def get_incident_dossier(
    asset_id: str = "CAP-01",
    batch_id: str = "BATCH-205",
    start_ts: str = "2026-10-01T14:00:00Z",
    end_ts: str = "2026-10-01T16:00:00Z",
    tenant_id: str = Depends(get_tenant),
):
    from backend.agent.tools import (
        detect_changepoints_live,
        get_metric_window_live,
        inspect_images_live,
        verify_join,
    )

    met = get_metric_window_live(tenant_id, asset_id, start_ts, end_ts)
    cp = detect_changepoints_live(tenant_id, asset_id, start_ts, end_ts)
    imgs = inspect_images_live(tenant_id, asset_id, batch_id)
    join_status = verify_join([met] + imgs)
    return {
        "tenant_id": tenant_id,
        "asset_id": asset_id,
        "batch_id": batch_id,
        "metrics": met,
        "changepoints": cp,
        "images": imgs,
        "join_status": join_status,
    }


class NLPAnalyzeRequest(BaseModel):
    text: str


@app.post("/v1/nlp/analyze")
def analyze_nlp(req: NLPAnalyzeRequest):
    from backend.nlp.ner.ner_pipeline import (
        extract_entities_from_bio,
        gazetteer_ner_bio,
        link_asset_entity,
    )
    from backend.nlp.normalize_ar import detect_language, normalize_text

    norm = normalize_text(req.text)
    lang = detect_language(req.text)
    toks, tags = gazetteer_ner_bio(norm)
    entities = extract_entities_from_bio(toks, tags)
    linked_asset = link_asset_entity(
        entities["ASSET"][0] if entities["ASSET"] else "",
        PROJECT_ROOT / "backend" / "nlp" / "asset_registry.json",
    )
    vec, clf, _ = _get_nlp_models()
    X = vec.transform([norm])
    probs_arr = clf.predict_proba(X)[0]
    if X.nnz == 0 or float(probs_arr.max()) < 0.25:
        pred_cause = "other (no known keywords)"
    else:
        pred_cause = str(clf.predict(X)[0])
    class_probs = {str(c): round(float(p), 4) for c, p in zip(clf.classes_, probs_arr)}

    return {
        "raw_text": req.text,
        "normalized_text": norm,
        "language": lang,
        "bio_tokens": [{"token": t, "tag": g} for t, g in zip(toks, tags)],
        "entities": entities,
        "linked_asset_id": linked_asset,
        "predicted_cause": pred_cause,
        "cause_probabilities": class_probs,
    }


class RAGSearchRequest(BaseModel):
    query: str
    asset_id: Optional[str] = None
    top_k: int = 4


@app.post("/v1/rag/search")
def rag_search(req: RAGSearchRequest, tenant_id: str = Depends(get_tenant)):
    from backend.rag.hybrid import hybrid_search

    idx = _get_rag_index()
    hits = hybrid_search(
        idx,
        query=req.query,
        tenant_id=tenant_id,
        asset_id=req.asset_id or None,
        top_k=req.top_k,
    )
    return {"query": req.query, "tenant_id": tenant_id, "hits": hits}


class CreateInvRequest(BaseModel):
    question: str
    tenant_id: str = "tenant_demo"
    asset_id: str = "CAP-01"
    batch_id: str = "BATCH-205"
    start_ts: str = "2026-10-01T14:00:00Z"
    end_ts: str = "2026-10-01T16:00:00Z"


class ReviewRequest(BaseModel):
    decision: str
    reviewer: str


@app.post("/v1/investigations")
def create_investigation(
    req: CreateInvRequest,
    tenant_id: str = Depends(get_tenant),
    user: Optional[AuthUser] = Depends(get_optional_user),
):
    from backend.agent.graph import run_investigation_agent

    payload = req.model_dump()
    if user is not None:
        payload["tenant_id"] = user.tenant_id
    elif not payload.get("tenant_id"):
        payload["tenant_id"] = tenant_id
    inv = run_investigation_agent(**payload)
    INVESTIGATIONS[inv.id] = inv
    return inv


@app.get("/v1/investigations")
def list_investigations(
    tenant_id: str = Depends(get_tenant),
    user: Optional[AuthUser] = Depends(get_optional_user),
) -> List[Investigation]:
    if user is not None:
        return [inv for inv in INVESTIGATIONS.values() if inv.tenant_id == user.tenant_id]
    return list(INVESTIGATIONS.values())


@app.post("/v1/investigations/{inv_id}/review")
def review_investigation(
    inv_id: str,
    req: ReviewRequest,
    tenant_id: str = Depends(get_tenant),
    user: AuthUser = Depends(require_roles("engineer", "admin")),
):
    if inv_id not in INVESTIGATIONS:
        raise HTTPException(status_code=404, detail="Investigation not found")
    inv = INVESTIGATIONS[inv_id]
    if require_auth_enabled() and inv.tenant_id != user.tenant_id:
        raise HTTPException(status_code=403, detail="Cross-tenant review forbidden")
    inv.human_review = req.decision
    inv.reviewer = req.reviewer
    if req.decision == "approved":
        from backend.agent.tools import save_confirmed_incident

        save_confirmed_incident(inv)
    return inv


@app.get("/v1/investigations/{inv_id}/export")
def export_investigation(
    inv_id: str,
    tenant_id: str = Depends(get_tenant),
    user: Optional[AuthUser] = Depends(get_optional_user),
):
    if inv_id not in INVESTIGATIONS:
        raise HTTPException(status_code=404, detail="Investigation not found")
    inv = INVESTIGATIONS[inv_id]
    if user is not None and inv.tenant_id != user.tenant_id:
        raise HTTPException(status_code=403, detail="Cross-tenant export forbidden")
    from backend.reporting.pdf_export import export_investigation_pdf

    pdf_path = export_investigation_pdf(
        inv, PROJECT_ROOT / "artifacts" / f"{inv_id}.pdf"
    )
    return FileResponse(path=str(pdf_path), media_type="application/pdf", filename=f"{inv_id}.pdf")
