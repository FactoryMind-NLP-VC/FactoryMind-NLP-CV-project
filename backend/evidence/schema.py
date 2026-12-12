"""Evidence store schema (SQLite; SQL is Postgres-portable). Data contract columns:
tenant_id, line_id, asset_id, batch_id, timestamp_utc (Plan 2.3)."""
from __future__ import annotations
import os
import sqlite3

DDL = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS upload (
  upload_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, filename TEXT, kind TEXT NOT NULL
    CHECK (kind IN ('quality_events','signals')),
  sha256 TEXT NOT NULL, n_bytes INTEGER NOT NULL, path TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')));
CREATE TABLE IF NOT EXISTS ingestion (
  ingestion_id TEXT PRIMARY KEY, upload_id TEXT NOT NULL REFERENCES upload(upload_id),
  tenant_id TEXT NOT NULL, status TEXT NOT NULL, rows_total INTEGER, rows_loaded INTEGER,
  rows_flagged INTEGER, rows_rejected INTEGER,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')));
CREATE TABLE IF NOT EXISTS ingestion_flag (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ingestion_id TEXT NOT NULL REFERENCES ingestion(ingestion_id),
  row_number INTEGER NOT NULL, flag TEXT NOT NULL, detail TEXT);
CREATE TABLE IF NOT EXISTS quality_event (
  id INTEGER PRIMARY KEY AUTOINCREMENT, tenant_id TEXT NOT NULL, line_id TEXT NOT NULL,
  asset_id TEXT, batch_id TEXT, timestamp_utc TEXT,            -- NULL when missing/unparseable (never repaired)
  timestamp_raw TEXT, ts_flag TEXT NOT NULL DEFAULT 'ok'
    CHECK (ts_flag IN ('ok','missing_timestamp','out_of_order','assumed_utc')),
  sku TEXT, shift TEXT, produced INTEGER NOT NULL CHECK (produced >= 0),
  rejected INTEGER NOT NULL CHECK (rejected >= 0 AND rejected <= produced),
  join_quality TEXT NOT NULL DEFAULT 'same_batch_only'
    CHECK (join_quality IN ('exact_timestamp','same_batch_only')),
  ingestion_id TEXT REFERENCES ingestion(ingestion_id),
  UNIQUE (tenant_id, line_id, asset_id, batch_id, timestamp_utc));
CREATE INDEX IF NOT EXISTS ix_qe_line_ts ON quality_event (tenant_id, line_id, timestamp_utc);
CREATE TABLE IF NOT EXISTS signal_sample (
  id INTEGER PRIMARY KEY AUTOINCREMENT, tenant_id TEXT NOT NULL, line_id TEXT NOT NULL,
  asset_id TEXT, batch_id TEXT, timestamp_utc TEXT NOT NULL, signal_name TEXT NOT NULL,
  value REAL NOT NULL, unit TEXT,
  join_quality TEXT NOT NULL DEFAULT 'same_batch_only'
    CHECK (join_quality IN ('exact_timestamp','same_batch_only')),
  ingestion_id TEXT REFERENCES ingestion(ingestion_id));
CREATE INDEX IF NOT EXISTS ix_ss_line_ts ON signal_sample (tenant_id, line_id, timestamp_utc);
CREATE TABLE IF NOT EXISTS investigation (
  investigation_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, line_id TEXT NOT NULL, title TEXT,
  status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open','pending_signoff','closed')),
  window_start TEXT NOT NULL, window_end TEXT NOT NULL, cause_family TEXT,
  signoff_by TEXT, signoff_at TEXT,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')));
CREATE TABLE IF NOT EXISTS evidence_item (
  evidence_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL,
  investigation_id TEXT NOT NULL REFERENCES investigation(investigation_id),
  kind TEXT NOT NULL CHECK (kind IN ('metric','changepoint','spc_alarm','image','document','query')),
  payload_json TEXT NOT NULL, source TEXT, join_quality TEXT
    CHECK (join_quality IS NULL OR join_quality IN ('exact_timestamp','same_batch_only')),
  created_by TEXT, created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')));
"""


def connect(path: str | None = None) -> sqlite3.Connection:
    path = path or os.getenv("FM_DB", "factorymind.db")
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(DDL)
    return conn
