from pathlib import Path
from typing import Dict
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from backend.agent.graph import run_investigation_agent
from backend.contracts import Investigation
from backend.reporting.pdf_export import export_investigation_pdf

app = FastAPI(title="FactoryMind v2 — Member 3 API")
INVESTIGATIONS: Dict[str, Investigation] = {}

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
def create_investigation(req: CreateInvRequest):
    inv = run_investigation_agent(**req.model_dump())
    INVESTIGATIONS[inv.id] = inv
    return inv

@app.post("/v1/investigations/{inv_id}/review")
def review_investigation(inv_id: str, req: ReviewRequest):
    if inv_id not in INVESTIGATIONS:
        raise HTTPException(status_code=404, detail="Investigation not found")
    inv = INVESTIGATIONS[inv_id]
    inv.human_review = req.decision
    inv.reviewer = req.reviewer
    return inv

@app.get("/v1/investigations/{inv_id}/export")
def export_investigation(inv_id: str):
    if inv_id not in INVESTIGATIONS:
        raise HTTPException(status_code=404, detail="Investigation not found")
    pdf_path = export_investigation_pdf(INVESTIGATIONS[inv_id], Path(f"artifacts/{inv_id}.pdf"))
    return FileResponse(path=str(pdf_path), media_type="application/pdf", filename=f"{inv_id}.pdf")