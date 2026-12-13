"""Event outbox. Events are written in the same transaction as the state change they describe,
so the stream can never claim something the database does not hold (and vice versa)."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from atlas.contracts import validate_payload
from atlas.metadata import Database, dumps, new_id, utcnow


def emit(
    conn: sqlite3.Connection,
    *,
    project_id: str,
    kind: str,
    payload: dict[str, Any],
    source: str,
    run_id: str | None = None,
    correlation_id: str | None = None,
) -> dict[str, Any]:
    clean = validate_payload(kind, payload)
    seq = conn.execute(
        "SELECT COALESCE(MAX(sequence), 0) + 1 FROM events WHERE project_id = ?", (project_id,)
    ).fetchone()[0]
    event = {
        "event_id": new_id("evt"),
        "project_id": project_id,
        "run_id": run_id,
        "sequence": seq,
        "type": kind,
        "source": source,
        "timestamp": utcnow(),
        "correlation_id": correlation_id,
        "payload": clean,
    }
    conn.execute(
        """INSERT INTO events(id, project_id, run_id, sequence, kind, source, ts, correlation_id, payload_json)
           VALUES (?,?,?,?,?,?,?,?,?)""",
        (
            event["event_id"],
            project_id,
            run_id,
            seq,
            kind,
            source,
            event["timestamp"],
            correlation_id,
            dumps(clean),
        ),
    )
    return event


def _row_to_event(r) -> dict[str, Any]:
    return {
        "event_id": r["id"],
        "project_id": r["project_id"],
        "run_id": r["run_id"],
        "sequence": r["sequence"],
        "type": r["kind"],
        "source": r["source"],
        "timestamp": r["ts"],
        "correlation_id": r["correlation_id"],
        "payload": json.loads(r["payload_json"]),
    }


def read_events(
    db: Database, *, project_id: str, after: int = 0, run_id: str | None = None, limit: int = 500
) -> list[dict[str, Any]]:
    sql = "SELECT * FROM events WHERE project_id = ? AND sequence > ?"
    params: list[Any] = [project_id, after]
    if run_id:
        sql += " AND run_id = ?"
        params.append(run_id)
    sql += " ORDER BY sequence LIMIT ?"
    params.append(limit)
    return [_row_to_event(r) for r in db.all(sql, tuple(params))]
