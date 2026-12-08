"""Durable state. Every fact the engine needs to resume lives in these tables.

SQLite in WAL mode by default (one file, zero setup). The schema is plain SQL
so it ports to PostgreSQL unchanged apart from the connection.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS workflow_runs (
  run_id TEXT PRIMARY KEY,
  workflow_id TEXT NOT NULL,
  idempotency_key TEXT NOT NULL UNIQUE,
  spec_json TEXT NOT NULL,
  spec_digest TEXT NOT NULL,
  spec_version TEXT NOT NULL,
  state TEXT NOT NULL,                 -- queued|running|awaiting_approval|completed|failed|cancelled|denied
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL,
  completed_at REAL,
  cost_usd REAL NOT NULL DEFAULT 0,
  tokens INTEGER NOT NULL DEFAULT 0,
  failure_cause TEXT,
  lease_owner TEXT,
  lease_until REAL
);
CREATE TABLE IF NOT EXISTS task_runs (
  task_id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL REFERENCES workflow_runs(run_id),
  name TEXT NOT NULL,
  tool TEXT NOT NULL,
  attempt INTEGER NOT NULL,
  status TEXT NOT NULL,                -- running|succeeded|failed|dead_letter|skipped
  input_hash TEXT NOT NULL,
  output_ref TEXT,
  error_code TEXT,
  started_at REAL NOT NULL,
  finished_at REAL
);
CREATE INDEX IF NOT EXISTS ix_task_runs_run ON task_runs(run_id, name, status);
CREATE TABLE IF NOT EXISTS tool_events (
  event_id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  task_name TEXT NOT NULL,
  tool_name TEXT NOT NULL,
  attempt INTEGER NOT NULL,
  latency_ms REAL NOT NULL,
  outcome TEXT NOT NULL,               -- ok|error
  error_code TEXT,
  cost_usd REAL NOT NULL DEFAULT 0,
  provenance TEXT,
  ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_tool_events_run ON tool_events(run_id);
CREATE TABLE IF NOT EXISTS artifacts (
  artifact_id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  task_name TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS approval_requests (
  approval_id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL UNIQUE,
  proposed_diff TEXT NOT NULL,
  payload_hash TEXT NOT NULL,
  n_records INTEGER NOT NULL,
  decision TEXT,                       -- NULL until decided: approved|denied
  actor TEXT,
  reason TEXT,
  signature TEXT,
  created_at REAL NOT NULL,
  decided_at REAL
);
CREATE TABLE IF NOT EXISTS staged_exports (
  run_id TEXT NOT NULL,
  address_id TEXT NOT NULL,
  zip TEXT NOT NULL,
  p_conversion REAL NOT NULL,
  model_version TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'staged', -- staged|committed|discarded
  PRIMARY KEY (run_id, address_id)
);
CREATE TABLE IF NOT EXISTS model_scores (
  run_id TEXT NOT NULL,
  address_id TEXT NOT NULL,
  model_version TEXT NOT NULL,
  p_conversion REAL NOT NULL,
  scored_at REAL NOT NULL,
  PRIMARY KEY (run_id, address_id, model_version)
);
CREATE TABLE IF NOT EXISTS dead_letters (
  task_id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  task_name TEXT NOT NULL,
  reason TEXT NOT NULL,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_log (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT,
  actor TEXT NOT NULL,
  action TEXT NOT NULL,
  detail TEXT,
  ts REAL NOT NULL
);
-- Business data (synthetic)
CREATE TABLE IF NOT EXISTS candidate_addresses (
  address_id TEXT NOT NULL,
  street TEXT NOT NULL,
  zip TEXT NOT NULL,
  effective_date TEXT NOT NULL,
  building_type TEXT NOT NULL,
  median_income_k REAL NOT NULL,
  density_per_sqmi REAL NOT NULL,
  dist_to_node_ft REAL NOT NULL,
  competitor_fiber INTEGER NOT NULL,
  prior_inquiry INTEGER NOT NULL,
  housing_age_yrs REAL NOT NULL,
  notes TEXT
);
CREATE INDEX IF NOT EXISTS ix_cand_zip ON candidate_addresses(zip, effective_date);
CREATE TABLE IF NOT EXISTS serviceability_windows (
  zip TEXT PRIMARY KEY,
  serviceable_from TEXT NOT NULL
);
-- The external CRM, simulated. Real CRMs accept an Idempotency-Key header;
-- the unique key here is that contract.
CREATE TABLE IF NOT EXISTS crm_ledger (
  idempotency_key TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  payload_hash TEXT NOT NULL,
  n_records INTEGER NOT NULL,
  committed_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS crm_received (
  delivery_id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  address_id TEXT NOT NULL,
  received_at REAL NOT NULL
);
"""


def db_path() -> str:
    return os.environ.get("ATLAS_DB", str(Path.cwd() / "atlas.db"))


def connect(path: str | None = None) -> sqlite3.Connection:
    con = sqlite3.connect(path or db_path(), timeout=30, isolation_level=None)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=FULL")
    con.execute("PRAGMA foreign_keys=ON")
    return con


def init(con: sqlite3.Connection) -> None:
    con.executescript(SCHEMA)


@contextmanager
def tx(con: sqlite3.Connection):
    """One atomic unit. Either every write inside lands, or none does."""
    con.execute("BEGIN IMMEDIATE")
    try:
        yield con
        con.execute("COMMIT")
    except BaseException:
        con.execute("ROLLBACK")
        raise


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def audit(con: sqlite3.Connection, run_id: str | None, actor: str, action: str, detail: dict | str | None = None) -> None:
    con.execute(
        "INSERT INTO audit_log(run_id, actor, action, detail, ts) VALUES (?,?,?,?,?)",
        (run_id, actor, action, json.dumps(detail) if isinstance(detail, dict) else detail, time.time()),
    )
