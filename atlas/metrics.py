"""Operational metrics computed straight from the durable tables."""
from __future__ import annotations

import sqlite3

import numpy as np


def summary(con: sqlite3.Connection) -> dict:
    runs = [dict(r) for r in con.execute("SELECT state, created_at, completed_at, cost_usd, failure_cause FROM workflow_runs")]
    done = [r for r in runs if r["completed_at"]]
    dur = np.array([r["completed_at"] - r["created_at"] for r in done]) if done else np.array([0.0])
    ok = [r for r in runs if r["state"] == "completed"]
    causes: dict[str, int] = {}
    for r in runs:
        if r["failure_cause"] and r["state"] in ("failed", "rejected", "denied", "cancelled"):
            k = r["failure_cause"].split(":")[0] if not r["failure_cause"].startswith("dead_letter") else ":".join(r["failure_cause"].split(":")[:2])
            causes[k] = causes.get(k, 0) + 1
    tools = [dict(r) for r in con.execute("SELECT tool_name, COUNT(*) AS calls, SUM(outcome='error') AS errors, AVG(latency_ms) AS avg_ms FROM tool_events GROUP BY tool_name ORDER BY tool_name")]
    states: dict[str, int] = {}
    for r in runs:
        states[r["state"]] = states.get(r["state"], 0) + 1
    return {
        "runs": len(runs),
        "states": states,
        "completion_rate": round(len(ok) / len(runs), 4) if runs else None,
        "p50_s": round(float(np.percentile(dur, 50)), 3),
        "p95_s": round(float(np.percentile(dur, 95)), 3),
        "cost_per_completed_usd": round(sum(r["cost_usd"] for r in ok) / len(ok), 4) if ok else None,
        "total_cost_usd": round(sum(r["cost_usd"] for r in runs), 4),
        "failure_causes": dict(sorted(causes.items(), key=lambda kv: -kv[1])),
        "tools": tools,
        "duplicate_crm_deliveries": con.execute("SELECT COUNT(*) - COUNT(DISTINCT run_id || address_id) FROM crm_received").fetchone()[0],
        "dead_letters": con.execute("SELECT COUNT(*) FROM dead_letters").fetchone()[0],
    }
