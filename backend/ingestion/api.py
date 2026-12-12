"""FastAPI service: POST /v1/uploads, POST /v1/ingestions, GET /v1/lines/{id}/quality (+ investigations).
Tenant scope is injected from the X-Tenant-ID header, never taken from request bodies."""
from __future__ import annotations
import hashlib
import os
import uuid
from typing import Optional
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel
from ..evidence.schema import connect
from . import analytics, ingest

MAX_BYTES = 50 * 1024 * 1024
app = FastAPI(title="FactoryMind v2 - Member 2 (ingestion & quality)")


def get_conn():
    conn = connect()
    try:
        yield conn
    finally:
        conn.close()


def tenant(x_tenant_id: str = Header(...)) -> str:
    if not x_tenant_id.strip():
        raise HTTPException(400, "X-Tenant-ID required")
    return x_tenant_id.strip()


@app.post("/v1/uploads")
async def create_upload(kind: str = Form(...), file: UploadFile = File(...),
                        tenant_id: str = Depends(tenant), conn=Depends(get_conn)):
    if kind not in ("quality_events", "signals"):
        raise HTTPException(422, "kind must be quality_events or signals")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "file too large")
    uid = f"UPL-{uuid.uuid4().hex[:10]}"
    d = os.getenv("FM_UPLOAD_DIR", "uploads"); os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{uid}.csv")
    with open(path, "wb") as fh:
        fh.write(data)
    sha = hashlib.sha256(data).hexdigest()
    conn.execute("INSERT INTO upload (upload_id,tenant_id,filename,kind,sha256,n_bytes,path) VALUES (?,?,?,?,?,?,?)",
                 (uid, tenant_id, file.filename, kind, sha, len(data), path))
    conn.commit()
    return dict(upload_id=uid, kind=kind, sha256=sha, bytes=len(data))


class IngestionIn(BaseModel):
    upload_id: str


@app.post("/v1/ingestions")
def create_ingestion(body: IngestionIn, tenant_id: str = Depends(tenant), conn=Depends(get_conn)):
    try:
        return ingest.ingest_csv(conn, body.upload_id, tenant_id)
    except ingest.IngestError as e:
        raise HTTPException(422, str(e))


@app.get("/v1/ingestions/{ingestion_id}/flags")
def ingestion_flags(ingestion_id: str, tenant_id: str = Depends(tenant), conn=Depends(get_conn)):
    ok = conn.execute("SELECT 1 FROM ingestion WHERE ingestion_id=? AND tenant_id=?", (ingestion_id, tenant_id)).fetchone()
    if not ok:
        raise HTTPException(404, "ingestion not found")
    rows = conn.execute("SELECT row_number, flag, detail FROM ingestion_flag WHERE ingestion_id=? ORDER BY row_number LIMIT 1000",
                        (ingestion_id,)).fetchall()
    return [dict(r) for r in rows]


@app.get("/v1/lines/{line_id}/quality")
def line_quality(line_id: str, bucket: str = "1h", t_from: Optional[str] = None, t_to: Optional[str] = None,
                 sku: Optional[str] = None, conf: float = 0.95, baseline_buckets: Optional[int] = None,
                 tenant_id: str = Depends(tenant), conn=Depends(get_conn)):
    if bucket not in analytics.BUCKETS:
        raise HTTPException(422, f"bucket must be one of {list(analytics.BUCKETS)}")
    if not 0.5 <= conf < 1:
        raise HTTPException(422, "conf must be in [0.5, 1)")
    return analytics.quality_timeline(conn, tenant_id, line_id, bucket, t_from, t_to, sku, conf, baseline_buckets)


class InvestigationIn(BaseModel):
    line_id: str
    title: str
    window_start: str
    window_end: str
    cause_family: Optional[str] = None


@app.post("/v1/investigations")
def create_investigation(body: InvestigationIn, tenant_id: str = Depends(tenant), conn=Depends(get_conn)):
    iid = f"INV-{uuid.uuid4().hex[:8]}"
    conn.execute("INSERT INTO investigation (investigation_id,tenant_id,line_id,title,window_start,window_end,cause_family)"
                 " VALUES (?,?,?,?,?,?,?)", (iid, tenant_id, body.line_id, body.title, body.window_start,
                                             body.window_end, body.cause_family))
    conn.commit()
    return dict(investigation_id=iid)


@app.get("/v1/investigations/{iid}/reject-rates")
def investigation_rates(iid: str, pre_hours: Optional[float] = None, post_hours: Optional[float] = None,
                        tenant_id: str = Depends(tenant), conn=Depends(get_conn)):
    r = conn.execute("SELECT * FROM investigation WHERE investigation_id=? AND tenant_id=?", (iid, tenant_id)).fetchone()
    if not r:
        raise HTTPException(404, "investigation not found")
    return analytics.compare_periods(conn, tenant_id, r["line_id"], r["window_start"], r["window_end"],
                                     pre_hours=pre_hours, post_hours=post_hours)
