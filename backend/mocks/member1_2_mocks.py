# backend/mocks/member1_2_mocks.py
from typing import Any, Dict, List


def mock_get_metric_window(
    tenant_id: str, asset_id: str, start_ts: str, end_ts: str
) -> Dict[str, Any]:
    if asset_id in ("UNKNOWN-99", "MISSING"):
        return {
            "evidence_id": "EV-MET-MISSING",
            "type": "metric_window",
            "tenant_id": tenant_id,
            "asset_id": asset_id,
            "found": False,
            "link_quality": "mismatched",
        }
    return {
        "evidence_id": f"EV-MET-{asset_id}-01",
        "type": "metric_window",
        "tenant_id": tenant_id,
        "asset_id": asset_id,
        "event_range": {"start": start_ts, "end": end_ts},
        "n_produced": 5000,
        "n_rejected": 145,
        "reject_rate": 2.9,
        "baseline_rate": 1.1,
        "wilson_ci_95": [2.47, 3.40],
        "p_value": 0.0001,
        "found": True,
        "link_quality": "exact_timestamp",
    }


def mock_detect_changepoints(
    tenant_id: str, asset_id: str, start_ts: str, end_ts: str
) -> Dict[str, Any]:
    return {
        "evidence_id": f"EV-CP-{asset_id}-01",
        "type": "metric_window",
        "tenant_id": tenant_id,
        "asset_id": asset_id,
        "changepoints": [{"ts_utc": start_ts, "method": "PELT", "confidence": 0.92}],
        "link_quality": "exact_timestamp",
    }


def mock_inspect_images(
    tenant_id: str, asset_id: str, batch_id: str, force_weak_join: bool = False
) -> List[Dict[str, Any]]:
    defect = "cap_tilted" if "CAP" in asset_id else "label_skewed"
    return [
        {
            "evidence_id": f"EV-IMG-{asset_id}-01",
            "type": "image",
            "tenant_id": tenant_id,
            "asset_id": asset_id,
            "batch_id": batch_id,
            "anomaly_score": 0.87,
            "predicted_defect": defect,
            "model_version": "patchcore_v1_mock",
            "link_quality": "same_batch_only" if force_weak_join else "exact_timestamp",
        }
    ]