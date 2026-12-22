from pathlib import Path
import textwrap
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from backend.contracts import Investigation


def export_investigation_pdf(inv: Investigation, output_path: Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(output_path), pagesize=letter)
    y = 750
    raw_lines = [
        f"FactoryMind v2 - Audit-Stamped Investigation Report ({inv.id})",
        f"Tenant: {inv.tenant_id} | Status: {inv.status} | Data: Simulated / Coursework",
        f"Human Review: {inv.human_review.upper()} (Reviewer: {inv.reviewer or 'None'})",
        f"Question: {inv.question}",
        f"Resolved Filters: {inv.resolved_filters}",
        f"Claims: {inv.claim_records}",
        f"Audit Steps Logged: {len(inv.audit_log)}",
    ]
    for raw in raw_lines:
        wrapped = textwrap.wrap(str(raw), width=88) or [""]
        for line in wrapped:
            if y < 60:
                c.showPage()
                y = 750
            c.drawString(50, y, line)
            y -= 18
        y -= 6
    c.save()
    return output_path
