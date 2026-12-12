"""CSV ingestion with explicit flagging - timestamps are NEVER silently repaired or re-sorted."""
from __future__ import annotations
import io
import re
import uuid
import numpy as np
import pandas as pd

CONTRACT = ["tenant_id", "line_id", "asset_id", "batch_id", "timestamp_utc"]
RESERVED = set(CONTRACT) | {"produced", "rejected", "sku", "shift", "true_cause", "in_incident",
                            "defect_type", "signal_name", "value", "unit"}
_TZ = re.compile(r"(Z|[+-]\d{2}:?\d{2})\s*$")


class IngestError(ValueError):
    pass


def _flag(conn, ing_id, row, flag, detail=""):
    conn.execute("INSERT INTO ingestion_flag (ingestion_id,row_number,flag,detail) VALUES (?,?,?,?)",
                 (ing_id, row, flag, detail))


def ingest_csv(conn, upload_id: str, tenant_id: str) -> dict:
    up = conn.execute("SELECT * FROM upload WHERE upload_id=? AND tenant_id=?", (upload_id, tenant_id)).fetchone()
    if up is None:
        raise IngestError("upload not found for this tenant")
    df = pd.read_csv(up["path"], dtype=str, keep_default_na=False)
    missing = [c for c in ["tenant_id", "line_id", "timestamp_utc"] if c not in df.columns]
    if missing:
        raise IngestError(f"missing required columns: {missing}")
    if (df["tenant_id"] != tenant_id).any():
        raise IngestError("file contains rows for a different tenant_id")
    ing_id = f"ING-{uuid.uuid4().hex[:10]}"
    conn.execute("INSERT INTO ingestion (ingestion_id,upload_id,tenant_id,status,rows_total) VALUES (?,?,?,?,?)",
                 (ing_id, upload_id, tenant_id, "running", len(df)))
    fn = _ingest_quality if up["kind"] == "quality_events" else _ingest_signals
    loaded, flagged, rejected = fn(conn, df, ing_id, tenant_id)
    _recompute_join_quality(conn, tenant_id)
    conn.execute("UPDATE ingestion SET status='done', rows_loaded=?, rows_flagged=?, rows_rejected=? WHERE ingestion_id=?",
                 (loaded, flagged, rejected, ing_id))
    conn.commit()
    flags = conn.execute("SELECT flag, COUNT(*) n FROM ingestion_flag WHERE ingestion_id=? GROUP BY flag", (ing_id,)).fetchall()
    return dict(ingestion_id=ing_id, kind=up["kind"], rows_total=len(df), rows_loaded=loaded,
                rows_flagged=flagged, rows_rejected=rejected, flags={r["flag"]: r["n"] for r in flags})


def _parse_ts(raw: str):
    """-> (iso_utc or None, assumed_utc: bool)"""
    raw = (raw or "").strip()
    if not raw:
        return None, False
    ts = pd.to_datetime(raw, utc=True, errors="coerce")
    if pd.isna(ts):
        return None, False
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ"), not _TZ.search(raw)


def _ingest_quality(conn, df, ing_id, tenant_id):
    for c in ["produced", "rejected"]:
        if c not in df.columns:
            raise IngestError(f"quality_events upload needs column '{c}'")
    loaded = flagged = rejected = 0
    prev_max = None
    for i, r in enumerate(df.to_dict("records"), start=2):    # row 1 = header
        try:
            prod, rej = int(float(r["produced"])), int(float(r["rejected"]))
            if prod < 0 or rej < 0 or rej > prod:
                raise ValueError
        except (ValueError, TypeError):
            _flag(conn, ing_id, i, "invalid_counts", f"produced={r['produced']!r} rejected={r['rejected']!r}")
            rejected += 1; continue
        ts, assumed = _parse_ts(r["timestamp_utc"])
        flag = "ok"
        if ts is None:
            flag = "missing_timestamp"; _flag(conn, ing_id, i, flag, repr(r["timestamp_utc"]))
        else:
            if prev_max is not None and ts < prev_max:
                flag = "out_of_order"; _flag(conn, ing_id, i, flag, f"{ts} < running max {prev_max}")
            elif assumed:
                flag = "assumed_utc"; _flag(conn, ing_id, i, flag, f"no timezone in {r['timestamp_utc']!r}")
            prev_max = ts if prev_max is None else max(prev_max, ts)
        try:
            conn.execute(
                "INSERT INTO quality_event (tenant_id,line_id,asset_id,batch_id,timestamp_utc,timestamp_raw,ts_flag,"
                "sku,shift,produced,rejected,ingestion_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (tenant_id, r["line_id"], r.get("asset_id") or None, r.get("batch_id") or None, ts,
                 r["timestamp_utc"], flag, r.get("sku") or None, r.get("shift") or None, prod, rej, ing_id))
            loaded += 1; flagged += flag != "ok"
        except Exception as e:  # UNIQUE violation -> duplicate
            _flag(conn, ing_id, i, "duplicate", str(e)); rejected += 1
    return loaded, flagged, rejected


def _ingest_signals(conn, df, ing_id, tenant_id):
    if "signal_name" in df.columns and "value" in df.columns:
        long = df
    else:
        sig_cols = [c for c in df.columns if c not in RESERVED]
        if not sig_cols:
            raise IngestError("no signal columns found")
        long = df.melt(id_vars=[c for c in CONTRACT if c in df.columns], value_vars=sig_cols,
                       var_name="signal_name", value_name="value")
        long["unit"] = ""
    loaded = rejected = 0
    for i, r in enumerate(long.to_dict("records"), start=2):
        ts, _ = _parse_ts(r["timestamp_utc"])
        try:
            val = float(r["value"])
            if ts is None or not np.isfinite(val):
                raise ValueError
        except (ValueError, TypeError):
            _flag(conn, ing_id, i, "invalid_signal_row", f"{r.get('signal_name')}={r.get('value')!r} ts={r['timestamp_utc']!r}")
            rejected += 1; continue
        conn.execute("INSERT INTO signal_sample (tenant_id,line_id,asset_id,batch_id,timestamp_utc,signal_name,value,unit,ingestion_id)"
                     " VALUES (?,?,?,?,?,?,?,?,?)",
                     (tenant_id, r["line_id"], r.get("asset_id") or None, r.get("batch_id") or None, ts,
                      r["signal_name"], val, r.get("unit") or None, ing_id))
        loaded += 1
    return loaded, 0, rejected


def _recompute_join_quality(conn, tenant_id: str):
    """exact_timestamp only when a signal sample exists at the identical (line, timestamp); else same_batch_only."""
    conn.execute("""UPDATE quality_event SET join_quality = CASE WHEN EXISTS (
        SELECT 1 FROM signal_sample s WHERE s.tenant_id=quality_event.tenant_id AND s.line_id=quality_event.line_id
        AND s.timestamp_utc=quality_event.timestamp_utc) THEN 'exact_timestamp' ELSE 'same_batch_only' END
        WHERE tenant_id=?""", (tenant_id,))
    conn.execute("""UPDATE signal_sample SET join_quality = CASE WHEN EXISTS (
        SELECT 1 FROM quality_event q WHERE q.tenant_id=signal_sample.tenant_id AND q.line_id=signal_sample.line_id
        AND q.timestamp_utc=signal_sample.timestamp_utc) THEN 'exact_timestamp' ELSE 'same_batch_only' END
        WHERE tenant_id=?""", (tenant_id,))
