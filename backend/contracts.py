# backend/contracts.py
from datetime import datetime, timezone
import os
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


def _default_attribution() -> str:
    return os.getenv("FM_PLANT_ATTRIBUTION", "FactoryMind v2 (simulated)")


class QualityEvent(BaseModel):
    id: str
    tenant_id: str
    line_id: str
    asset_id: str
    defect_type: str
    event_ts_utc: str
    timezone: str = "Africa/Cairo"
    batch_id: str
    n_produced: int
    n_rejected: int
    image_ids: List[str] = Field(default_factory=list)
    created_by: str = "system"
    verified_by: Optional[str] = None
    label_version: str = "v1.0"


class SignalSample(BaseModel):
    tenant_id: str
    asset_id: str
    metric_name: str
    metric_unit: str
    ts_utc: str
    value: float
    ingest_ts_utc: str
    source_file_id: str
    validation_flag: Literal["valid", "missing_ts", "out_of_order"] = "valid"


class EvidenceItem(BaseModel):
    evidence_id: str
    type: Literal["image", "metric_window", "document_span", "human_annotation"]
    tenant_id: str
    source_id: str
    hash: str
    event_range: Dict[str, str]
    asset_id: str
    batch_id: Optional[str] = None
    content_pointer: str
    model_version: str
    attribution: str = Field(default_factory=_default_attribution)
    license_scope: str = "internal_coursework"
    link_quality: Literal["exact_timestamp", "same_batch_only", "mismatched"] = "exact_timestamp"
    metadata: Dict[str, Any] = Field(default_factory=dict)


class Investigation(BaseModel):
    id: str
    tenant_id: str
    question: str
    resolved_filters: Dict[str, Any] = Field(default_factory=dict)
    claim_records: List[Dict[str, Any]] = Field(default_factory=list)
    human_review: Literal["pending", "approved", "overridden"] = "pending"
    reviewer: Optional[str] = None
    status: Literal["completed", "abstained", "needs_review"] = "needs_review"
    audit_log: List[Dict[str, Any]] = Field(default_factory=list)
    exported_report_id: Optional[str] = None
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )