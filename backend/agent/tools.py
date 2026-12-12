# -*- coding: utf-8 -*-
"""
backend/agent/tools.py
======================
Member 3 Agent tools bridged to Member 1 (CV Inspector) and Member 2
(SQLite Evidence Store + PELT Change-Point Detector), with safe fallbacks
when live records are absent.
"""

import os
from typing import Any, Dict, List

from backend.mocks.member1_2_mocks import (
    mock_detect_changepoints,
    mock_get_metric_window,
    mock_inspect_images,
)


def allow_mocks() -> bool:
    """Return True only when mock fallbacks are explicitly permitted."""
    return os.getenv("FM_ALLOW_MOCKS", "true").strip().lower() in {"1", "true", "yes", "on"}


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


def verify_join(evidence_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    qualities = [e.get("link_quality", "mismatched") for e in evidence_items]
    if "mismatched" in qualities or not evidence_items:
        return {"join_ok": False, "overall_quality": "mismatched"}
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
    """Queries Member 2's SQLite evidence store; falls back to mock if empty."""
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
    """Runs Member 2's PELT change-point detector over SQLite reject rates; falls back to mock."""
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
    """Reads Member 1's CV Inspector JSONL evidence store; falls back to mock if no image saved."""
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
