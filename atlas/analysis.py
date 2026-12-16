"""The browser's guided path: upload or sample, preview, confirm the goal, then the same checks and runs as
the CLI. Every step reuses the CLI's code (start.build_contract, Atlas.investigate, Atlas.readiness), so the
two paths cannot drift apart."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd

from atlas.data_engine.profile import infer_logical_type
from atlas.data_engine.synthetic import SyntheticConfig, generate
from atlas.metadata import utcnow
from atlas.service import Atlas, CommandRejected
from atlas.start import build_contract, explain_suggestions

PRACTICE = SyntheticConfig(seed=11, n_subscribers=900, n_months=10, monthly_new_subscribers=40)


def _archive(a: Atlas, project_id: str) -> None:
    with a.db.tx() as conn:
        conn.execute("UPDATE projects SET archived_at = ? WHERE id = ?", (utcnow(), project_id))


def _project_name(a: Atlas, stem: str) -> str:
    base = re.sub(r"[^A-Za-z0-9 _.\-]+", "", stem)[:48] or "analysis"
    taken = {r["name"] for r in a.db.all("SELECT name FROM projects")}
    name, k = base, 2
    while name in taken:
        name, k = f"{base} ({k})", k + 1
    return name


def start_upload(a: Atlas, filename: str, data: bytes, source_type: str = "upload") -> dict[str, Any]:
    """A new project holding one immutable dataset version. Nothing is trained or decided yet."""
    pid = a.ensure_project(_project_name(a, filename.rsplit(".", 1)[0]))
    try:
        dv = a.ingest(pid, filename, data, source_type=source_type)
    except Exception:
        _archive(a, pid)
        raise
    return preview(a, dv["id"])


def start_sample(a: Atlas) -> dict[str, Any]:
    df, _ = generate(PRACTICE)
    df = df.rename(
        columns={"subscriber_id": "customer_id", "snapshot_date": "as_of", "churn_30d": "cancelled"}
    )
    df["cancelled"] = df["cancelled"].map({1: "Yes", 0: "No"})
    return start_upload(
        a, "atlas_practice.csv", df.to_csv(index=False, lineterminator="\n").encode(), "synthetic"
    )


def preview(a: Atlas, dataset_version_id: str) -> dict[str, Any]:
    dv = a.db.one("SELECT * FROM dataset_versions WHERE id = ?", (dataset_version_id,))
    df = a.load_frame(dataset_version_id)
    cols = []
    for name in df.columns:
        s = df[name]
        ex = s.dropna().head(1)
        cols.append(
            {
                "name": str(name),
                "type": infer_logical_type(s, name).value,
                "missing": int(s.isna().sum()),
                "distinct": int(s.dropna().nunique()),
                "example": str(ex.iloc[0])[:40] if len(ex) else None,
            }
        )
    same = a.db.all(
        """SELECT p.name FROM dataset_versions d JOIN projects p ON p.id = d.project_id
           WHERE d.content_hash = ? AND d.id != ? AND p.archived_at IS NULL""",
        (dv["content_hash"], dataset_version_id),
    )
    head = df.head(10)
    return {
        "project_id": dv["project_id"],
        "dataset_version_id": dataset_version_id,
        "filename": dv["filename"],
        "format": dv["format"],
        "rows": int(dv["n_rows"]),
        "n_columns": int(dv["n_columns"]),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "same_file_in": [r["name"] for r in same],
        "columns": cols,
        "preview": {
            "columns": [str(c) for c in head.columns],
            "rows": json.loads(head.to_json(orient="values", date_format="iso")),
        },
        "suggestions": explain_suggestions(df),
    }


def create_analysis(a: Atlas, body: dict[str, Any], actor: str) -> dict[str, Any]:
    """Mission v1 from the confirmed goal, investigated straight away; returns the version and its readiness."""
    dsid = body["dataset_version_id"]
    dv = a.db.one("SELECT * FROM dataset_versions WHERE id = ?", (dsid,))
    if dv is None:
        raise KeyError(dsid)
    df = a.load_frame(dsid)
    contract = build_contract(
        df,
        dataset_version_id=dsid,
        name=body.get("name") or dv["filename"].rsplit(".", 1)[0],
        target=body["target"],
        entity=body["id"],
        date=body["date"],
        positive_label=body.get("positive_label"),
        horizon_days=int(body.get("horizon_days") or 30),
        split=body.get("split") or "temporal",
        metric=body.get("metric") or "average_precision",
        exclude=body.get("exclude") or [],
        models=body.get("models"),
        date_features=body.get("date_features", True),
    )
    existing = a.db.one(
        "SELECT current_version FROM missions WHERE project_id = ? AND name = ?",
        (dv["project_id"], contract["mission_id"]),
    )
    if existing:
        contract["version"] = existing["current_version"] + 1
    mv = a.create_mission_version(
        dv["project_id"], contract, created_by=actor, reason="goal confirmed in the browser"
    )
    a.investigate(mv["id"])
    return {"mission_version": mv, "readiness": a.readiness(mv["id"])}


def discard(a: Atlas, project_id: str) -> dict[str, Any]:
    a.project(project_id)
    _archive(a, project_id)
    return {"project_id": project_id, "archived": True}


def version_changes(a: Atlas, mission_version_id: str) -> dict[str, Any]:
    """Before and after for one mission version against the version it came from."""
    mv = a.mission_version(mission_version_id)
    prev = a.db.one(
        "SELECT id FROM mission_versions WHERE mission_id = ? AND version = ?",
        (mv["mission_id"], mv["version"] - 1),
    )
    c = mv["contract"]
    dv = a.db.one(
        "SELECT n_rows, n_columns, filename FROM dataset_versions WHERE id = ?", (c["dataset_version_id"],)
    )
    out: dict[str, Any] = {
        "version": mv["version"],
        "reason": mv["change_reason"],
        "rows": {"after": dv["n_rows"]},
        "dataset_file": dv["filename"],
    }
    if prev is None:
        out["first_version"] = True
        return out
    p = a.mission_version(prev["id"])["contract"]
    pdv = a.db.one("SELECT n_rows FROM dataset_versions WHERE id = ?", (p["dataset_version_id"],))
    out["previous_version_id"] = prev["id"]
    out["rows"]["before"] = pdv["n_rows"]
    out["excluded_added"] = [x for x in c["excluded_features"] if x not in p["excluded_features"]]
    out["excluded_removed"] = [x for x in p["excluded_features"] if x not in c["excluded_features"]]
    for key in ("model_families", "engineer_date_features"):
        if c.get(key) != p.get(key):
            out[key] = {"before": p.get(key), "after": c.get(key)}
    if c["validation"]["strategy"] != p["validation"]["strategy"]:
        out["split"] = {"before": p["validation"]["strategy"], "after": c["validation"]["strategy"]}
    return out


def capacity(a: Atlas, trial_id: str, list_sizes: list[int] | None = None) -> dict[str, Any]:
    """If you can act on only K rows, how many of them have the outcome? Validation rows, against random picks."""
    t = a.db.one("SELECT * FROM trials WHERE id = ?", (trial_id,))
    if t is None:
        raise KeyError(trial_id)
    f = a.store.get_frame(t["predictions_artifact_id"])
    y, p = f["y"].to_numpy(), f["p"].to_numpy()
    n, pos = len(y), int(y.sum())
    if list_sizes is None:
        list_sizes = []
        for k in sorted({k for k in (100, round(n * 0.05), round(n * 0.10), round(n * 0.20)) if 0 < k <= n}):
            if not list_sizes or k > list_sizes[-1] * 1.1:  # skip sizes within 10% of the previous one
                list_sizes.append(k)
    order = np.argsort(-p, kind="mergesort")
    rows = []
    for k in list_sizes:
        hits = int(y[order[:k]].sum())
        rows.append(
            {
                "k": int(k),
                "share_of_rows": k / n,
                "hits": hits,
                "precision": hits / k,
                "recall": hits / pos if pos else None,
                "random_hits": k * pos / n,
                "lift": (hits / k) / (pos / n) if pos else None,
            }
        )
    return {
        "trial_id": trial_id,
        "scope": "validation rows",
        "rows_scored": n,
        "positives": pos,
        "table": rows,
        "note": "Precision = share of the top K that had the outcome; random = what picking K at random would find on "
        "average. Choose K from your real capacity and costs before opening the final test.",
    }


def _original_file(a: Atlas, dv: dict) -> str:
    first = a.db.one(
        "SELECT filename FROM dataset_versions WHERE dataset_id = ? ORDER BY created_at LIMIT 1",
        (dv["dataset_id"],),
    )
    return first["filename"] if first else dv["filename"]


def export(a: Atlas, run_id: str) -> dict[str, Any]:
    """Everything a reviewer needs to check the run, without a single raw row."""
    snap = a.run_snapshot(run_id)
    run = snap["run"]
    mv = a.mission_version(run["mission_version_id"])
    dv = a.db.one("SELECT * FROM dataset_versions WHERE id = ?", (mv["contract"]["dataset_version_id"],))
    ds = a.db.one("SELECT logical_name, source_type FROM datasets WHERE id = ?", (dv["dataset_id"],))
    split = None
    task = next((t for t in snap["tasks"] if t["name"] == "split" and t["result"]), None)
    if task:
        row = a.db.one("SELECT manifest_artifact_id FROM splits WHERE id = ?", (task["result"]["split_id"],))
        split = a.store.get_json(row["manifest_artifact_id"])
    decisions = [
        dict(r)
        for r in a.db.all(
            "SELECT actor, action, rationale, scope_json, created_at FROM decisions WHERE run_id = ? ORDER BY created_at",
            (run_id,),
        )
    ]
    return {
        "kind": "atlas_run_export",
        "schema_version": 1,
        "generated_at": utcnow(),
        "run": {"id": run_id, "state": run["state"], "outcome": run["outcome"]},
        "source": {
            "file": _original_file(a, dv),
            "file_used": dv["filename"],
            "dataset": ds["logical_name"],
            "origin": ds["source_type"],
            "sha256": dv["content_hash"],
            "rows": dv["n_rows"],
            "columns": dv["n_columns"],
        },
        "mission": {"version_id": mv["id"], "version": mv["version"], "contract": mv["contract"]},
        "findings": [
            {k: f[k] for k in ("finding_id", "check", "severity", "status", "affected_columns", "summary")}
            for f in a.findings(mv["id"])
        ],
        "split": split,
        "evaluation": snap["evaluation"],
        "final_evaluation": snap["final_evaluation"],
        "holdout_prior_uses": snap["holdout_prior_uses"],
        "decisions": decisions,
        "raw_rows_included": False,
    }


__all__ = [
    "start_upload",
    "start_sample",
    "preview",
    "create_analysis",
    "discard",
    "version_changes",
    "capacity",
    "export",
    "CommandRejected",
    "pd",
]
