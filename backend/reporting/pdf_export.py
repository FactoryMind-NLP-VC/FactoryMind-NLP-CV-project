from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from backend.contracts import Investigation

def export_investigation_pdf(inv: Investigation, output_path: Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(output_path), pagesize=letter)
    y = 750
    lines = [
        f"FactoryMind v2 — Audit-Stamped Investigation Report ({inv.id})",
        f"Tenant: {inv.tenant_id} | Status: {inv.status} | Data: Simulated",
        f"Human Review: {inv.human_review.upper()} (Reviewer: {inv.reviewer or 'None'})",
        f"Question: {inv.question}",
        f"Claims: {inv.claim_records}",
        f"Audit Steps Logged: {len(inv.audit_log)}",
    ]
    for line in lines:
        c.drawString(50, y, line[:95])
        y -= 24
    c.save()
    return output_path