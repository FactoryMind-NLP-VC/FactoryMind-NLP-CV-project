# -*- coding: utf-8 -*-
"""
backend/agent/tools.py
======================
Member 3 Agent tools bridged to Member 1 (CV Inspector) and Member 2
(SQLite Evidence Store + PELT Change-Point Detector), with safe fallbacks
when FM_ALLOW_MOCKS=true (default false for production honesty).
"""

from datetime import datetime
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.mocks.member1_2_mocks import (
    mock_detect_changepoints,
    mock_get_metric_window,
    mock_inspect_images,
)
from backend.rag.answer_schema import AnswerContract

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIRMED_MEMORY_PATH = PROJECT_ROOT / "backend" / "agent" / "traces" / "confirmed_incidents.jsonl"


def allow_mocks() -> bool:
    """Return True only when mock fallbacks are explicitly permitted."""
    return os.getenv("FM_ALLOW_MOCKS", "false").strip().lower() in {"1", "true", "yes", "on"}


def _missing_metric_window(tenant_id: str, asset_id: str) -> Dict[str, Any]:
    return {
        "evidence_id": "EV-MET-MISSING",
        "type": "metric_window",
        "tenant_id": tenant_id,
        "asset_id": asset_id,
        "found": False,
        "source": "member2_sqlite",
        "link_quality": "mismatched",
    }


def _parse_iso_ts(val: Optional[str]) -> Optional[datetime]:
    if not val:
        return None
    try:
        return datetime.fromisoformat(str(val).replace("Z", "+00:00"))
    except ValueError:
        return None


def verify_join(
    evidence_items: List[Dict[str, Any]],
    expected_tenant_id: Optional[str] = None,
    max_ts_delta_hours: float = 24.0,
) -> Dict[str, Any]:
    if not evidence_items:
        return {"join_ok": False, "overall_quality": "mismatched", "reason": "empty_evidence"}

    if expected_tenant_id:
        for e in evidence_items:
            if e.get("tenant_id") and e.get("tenant_id") != expected_tenant_id:
                return {"join_ok": False, "overall_quality": "mismatched", "reason": "tenant_mismatch"}

    # Explicit missing/mismatched check on metric/changepoint/image items
    qualities = [e.get("link_quality", "exact_timestamp" if e.get("type") == "document_span" else "mismatched") for e in evidence_items]
    if "mismatched" in qualities:
        return {"join_ok": False, "overall_quality": "mismatched", "reason": "mismatched_link_quality"}

    # Check timestamp window overlap/delta across items with event_range
    starts, ends = [], []
    for e in evidence_items:
        er = e.get("event_range") or {}
        s_dt = _parse_iso_ts(er.get("start"))
        e_dt = _parse_iso_ts(er.get("end"))
        if s_dt:
            starts.append(s_dt)
        if e_dt:
            ends.append(e_dt)
    if len(starts) >= 2 and len(ends) >= 2:
        delta_h = abs((max(starts) - min(ends)).total_seconds()) / 3600.0
        if max(starts) > min(ends) and delta_h > max_ts_delta_hours:
            batches = {e.get("batch_id") for e in evidence_items if e.get("batch_id")}
            if len(batches) > 1:
                return {"join_ok": False, "overall_quality": "mismatched", "reason": f"ts_delta_{delta_h:.1f}h"}
            return {"join_ok": True, "overall_quality": "same_batch_only", "reason": f"ts_delta_{delta_h:.1f}h"}

    if "same_batch_only" in qualities:
        return {"join_ok": True, "overall_quality": "same_batch_only"}
    return {"join_ok": True, "overall_quality": "exact_timestamp"}


def get_metric_window_live(
    tenant_id: str,
    asset_id: str,
    start_ts: str,
    end_ts: str,
    line_id: str = "LINE-1",
) -> Dict[str, Any]:
    """Queries Member 2's SQLite evidence store; falls back to mock only if FM_ALLOW_MOCKS=true."""
    if asset_id in ("UNKNOWN-99", "MISSING"):
        return mock_get_metric_window(tenant_id, asset_id, start_ts, end_ts) if allow_mocks() else _missing_metric_window(tenant_id, asset_id)

    try:
        from backend.evidence.schema import connect
        from backend.ts.stats import wilson_ci

        conn = connect()
        try:
            row = conn.execute(
                """
                SELECT SUM(produced) AS n, SUM(rejected) AS k,
                       MIN(timestamp_utc) AS t_min, MAX(timestamp_utc) AS t_max,
                       SUM(join_quality='exact_timestamp') AS n_exact,
                       COUNT(*) AS cnt
                FROM quality_event
                WHERE tenant_id=? AND (asset_id=? OR line_id=?)
                  AND timestamp_utc IS NOT NULL
                """,
                (tenant_id, asset_id, line_id),
            ).fetchone()
        finally:
            conn.close()

        if row and row["n"] and int(row["n"]) > 0:
            n = int(row["n"])
            k = int(row["k"])
            rate_pct = round(100.0 * k / n, 2)
            lo, hi = wilson_ci(k, n, 0.95)
            link_q = "exact_timestamp" if row["n_exact"] == row["cnt"] else "same_batch_only"
            return {
                "evidence_id": f"EV-MET-{asset_id}-SQL",
                "type": "metric_window",
                "tenant_id": tenant_id,
                "asset_id": asset_id,
                "event_range": {"start": row["t_min"] or start_ts, "end": row["t_max"] or end_ts},
                "n_produced": n,
                "n_rejected": k,
                "reject_rate": rate_pct,
                "baseline_rate": 2.0,
                "wilson_ci_95": [round(lo * 100.0, 2), round(hi * 100.0, 2)],
                "found": True,
                "source": "member2_sqlite",
                "link_quality": link_q,
            }
    except Exception:
        pass

    return mock_get_metric_window(tenant_id, asset_id, start_ts, end_ts) if allow_mocks() else _missing_metric_window(tenant_id, asset_id)


def detect_changepoints_live(
    tenant_id: str,
    asset_id: str,
    start_ts: str,
    end_ts: str,
    line_id: str = "LINE-1",
) -> Dict[str, Any]:
    """Runs Member 2's PELT change-point detector over SQLite reject rates; falls back to mock if allowed."""
    if asset_id in ("UNKNOWN-99", "MISSING"):
        return {
            "evidence_id": f"EV-CP-{asset_id}-MISSING",
            "type": "metric_window",
            "tenant_id": tenant_id,
            "asset_id": asset_id,
            "changepoints": [],
            "found": False,
            "source": "member2_pelt",
            "link_quality": "mismatched",
        }
    try:
        import numpy as np
        from backend.evidence.schema import connect
        from backend.ts.changepoint import detect_pelt

        conn = connect()
        try:
            rows = conn.execute(
                """
                SELECT timestamp_utc, produced, rejected
                FROM quality_event
                WHERE tenant_id=? AND (asset_id=? OR line_id=?)
                  AND timestamp_utc IS NOT NULL AND produced > 0
                ORDER BY timestamp_utc
                LIMIT 500
                """,
                (tenant_id, asset_id, line_id),
            ).fetchall()
        finally:
            conn.close()

        if len(rows) >= 20:
            rates = np.array([r["rejected"] / r["produced"] for r in rows], dtype=float)
            cps = detect_pelt(rates)
            cp_objs = [
                {"ts_utc": rows[i]["timestamp_utc"], "method": "PELT", "confidence": 0.90}
                for i in cps[:5]
            ]
            return {
                "evidence_id": f"EV-CP-{asset_id}-PELT",
                "type": "metric_window",
                "tenant_id": tenant_id,
                "asset_id": asset_id,
                "changepoints": cp_objs,
                "source": "member2_pelt",
                "link_quality": "exact_timestamp",
            }
    except Exception:
        pass

    if allow_mocks():
        return mock_detect_changepoints(tenant_id, asset_id, start_ts, end_ts)
    return {
        "evidence_id": f"EV-CP-{asset_id}-MISSING",
        "type": "metric_window",
        "tenant_id": tenant_id,
        "asset_id": asset_id,
        "changepoints": [],
        "found": False,
        "source": "member2_pelt",
        "link_quality": "mismatched",
    }


def inspect_images_live(
    tenant_id: str,
    asset_id: str,
    batch_id: str,
) -> List[Dict[str, Any]]:
    """Reads Member 1's CV Inspector JSONL evidence store; falls back to mock if allowed."""
    if asset_id in ("UNKNOWN-99", "MISSING"):
        return []
    try:
        from backend.cv.inference import load_image_evidence_history

        history = load_image_evidence_history()
        matched = [
            ev.model_dump()
            for ev in history
            if ev.tenant_id == tenant_id and ev.asset_id == asset_id
        ]
        if matched:
            return matched[-3:]
    except Exception:
        pass

    if allow_mocks():
        return mock_inspect_images(tenant_id, asset_id, batch_id)
    return []


def save_confirmed_incident(inv: Any, memory_path: Path = CONFIRMED_MEMORY_PATH) -> Optional[Path]:
    """Persist ONLY human-approved investigations into long-term incident memory."""
    if getattr(inv, "human_review", None) != "approved":
        return None
    memory_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "investigation_id": inv.id,
        "tenant_id": inv.tenant_id,
        "asset_id": inv.resolved_filters.get("asset_id"),
        "batch_id": inv.resolved_filters.get("batch_id"),
        "question": inv.question,
        "finding": inv.claim_records[0].get("finding") if inv.claim_records else "",
        "reviewer": inv.reviewer,
        "created_at_utc": inv.created_at_utc,
    }
    with memory_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return memory_path


def find_similar_incidents(
    tenant_id: str,
    asset_id: str,
    query: str = "",
    memory_path: Path = CONFIRMED_MEMORY_PATH,
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Retrieve human-confirmed past incidents for the same tenant and asset."""
    if not memory_path.exists():
        return []
    q_toks = set((query or "").lower().split())
    hits: List[Dict[str, Any]] = []
    for line in memory_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("tenant_id") != tenant_id:
            continue
        if asset_id and rec.get("asset_id") != asset_id:
            continue
        txt_toks = set((rec.get("question", "") + " " + rec.get("finding", "")).lower().split())
        score = len(q_toks & txt_toks) / max(1, len(q_toks)) if q_toks else 1.0
        hits.append({**rec, "similarity": round(score, 3)})
    hits.sort(key=lambda x: x["similarity"], reverse=True)
    return hits[:top_k]


def abstain_or_request_review(reason: str, valid_ids: Optional[List[str]] = None) -> Dict[str, Any]:
    return {"finding": "cannot determine", "reason": reason, "valid_evidence_ids": valid_ids or []}


def draft_report(
    asset_id: str,
    met: Dict[str, Any],
    imgs: List[Dict[str, Any]],
    docs: List[Dict[str, Any]],
    similar: List[Dict[str, Any]],
    join_res: Dict[str, Any],
) -> AnswerContract:
    support_ids = [met["evidence_id"]]
    if imgs:
        support_ids.append(imgs[0]["evidence_id"])
    support_ids.extend(d["chunk_id"] for d in docs)

    assumptions = [f"Join quality: {join_res['overall_quality']}"]
    if similar:
        assumptions.append(f"Matched {len(similar)} human-confirmed past incident(s).")

    return AnswerContract(
        finding=f"Reject rate on {asset_id} reached {met['reject_rate']}% (baseline {met['baseline_rate']}%).",
        supporting_evidence_ids=support_ids,
        contradictory_evidence_ids=[],
        assumptions=assumptions,
        alternative_explanations=["Sensor or lighting variation could contribute to false rejects."],
        confidence_band="medium" if join_res["overall_quality"] == "same_batch_only" else "high",
        recommended_manual_checks=["Inspect physical alignment before restarting line."],
        not_enough_evidence=False,
    )
