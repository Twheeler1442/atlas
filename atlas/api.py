"""HTTP boundary. Every endpoint authenticates; deciding an approval needs the approver role."""
from __future__ import annotations

import json
import os
import threading

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import ValidationError

from . import db
from .engine import Engine, verify_signature
from .metrics import summary
from .spec import WorkflowSpec

app = FastAPI(title="ATLAS", version="0.1.0", description="Durable, approval-gated AI workflow orchestration")
_lock = threading.Lock()

DEFAULT_USERS = {"dev-operator": ["ops", "operator"], "dev-approver": ["thomas", "approver"], "dev-viewer": ["viewer", "viewer"]}


def users() -> dict:
    return json.loads(os.environ["ATLAS_USERS"]) if os.environ.get("ATLAS_USERS") else DEFAULT_USERS


def principal(x_api_key: str = Header(...)) -> tuple[str, str]:
    u = users().get(x_api_key)
    if not u:
        raise HTTPException(401, "unknown API key")
    return u[0], u[1]


def need(*roles: str):
    def dep(p=Depends(principal)):
        if p[1] not in roles:
            raise HTTPException(403, f"role {p[1]} may not do this")
        return p
    return dep


def con():
    c = db.connect()
    db.init(c)
    return c


def _resume(run_id: str) -> None:
    with _lock:  # one worker thread per process; the lease protects across processes
        Engine(con()).run(run_id)


@app.post("/workflow-runs", status_code=202)
def create_run(body: dict, bg: BackgroundTasks, p=Depends(need("operator"))):
    try:
        spec = WorkflowSpec.model_validate({**body, "tasks": []})
    except ValidationError as e:
        raise HTTPException(422, json.loads(e.json()))
    c = con()
    run_id = Engine(c).submit(spec, actor=p[0])
    state = c.execute("SELECT state, failure_cause FROM workflow_runs WHERE run_id=?", (run_id,)).fetchone()
    if state["state"] == "queued":
        bg.add_task(_resume, run_id)
    return {"run_id": run_id, "state": state["state"], "failure_cause": state["failure_cause"]}


@app.get("/workflow-runs/{run_id}")
def get_run(run_id: str, p=Depends(principal)):
    c = con()
    r = c.execute("SELECT * FROM workflow_runs WHERE run_id=?", (run_id,)).fetchone()
    if not r:
        raise HTTPException(404)
    tasks = [dict(t) for t in c.execute("SELECT name, tool, attempt, status, error_code, started_at, finished_at FROM task_runs WHERE run_id=? ORDER BY started_at", (run_id,))]
    appr = c.execute("SELECT approval_id, n_records, payload_hash, decision, actor, decided_at, signature IS NOT NULL AS signed FROM approval_requests WHERE run_id=?", (run_id,)).fetchone()
    out = {k: r[k] for k in r.keys() if k not in ("spec_json", "lease_owner", "lease_until")}
    return {**out, "tasks": tasks, "approval": dict(appr) if appr else None}


@app.post("/approvals/{approval_id}/decision")
def decide(approval_id: str, body: dict, bg: BackgroundTasks, p=Depends(need("approver"))):
    c = con()
    try:
        d = Engine(c).decide(approval_id, body.get("decision", ""), actor=p[0], role=p[1], reason=body.get("reason", ""))
    except KeyError:
        raise HTTPException(404)
    except ValueError as e:
        raise HTTPException(422, str(e))
    run_id = c.execute("SELECT run_id FROM approval_requests WHERE approval_id=?", (approval_id,)).fetchone()["run_id"]
    bg.add_task(_resume, run_id)
    return {"approval_id": approval_id, "decision": d}


@app.get("/artifacts/{run_id}/candidates")
def candidates(run_id: str, p=Depends(principal)):
    c = con()
    rows = c.execute("SELECT s.address_id, s.zip, s.p_conversion, s.status, s.model_version, a.street FROM staged_exports s JOIN candidate_addresses a ON a.address_id=s.address_id WHERE s.run_id=? ORDER BY s.p_conversion DESC", (run_id,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        if p[1] != "approver":
            d["street"] = "[redacted]"
        out.append(d)
    return {"run_id": run_id, "n": len(out), "rows": out}


@app.post("/workflow-runs/{run_id}/cancel")
def cancel(run_id: str, p=Depends(need("operator", "approver"))):
    return {"run_id": run_id, "state": Engine(con()).cancel(run_id, actor=p[0])}


@app.get("/audit/{run_id}")
def audit(run_id: str, p=Depends(principal)):
    c = con()
    log = [dict(r) for r in c.execute("SELECT seq, actor, action, detail, ts FROM audit_log WHERE run_id=? ORDER BY seq", (run_id,))]
    a = c.execute("SELECT * FROM approval_requests WHERE run_id=?", (run_id,)).fetchone()
    return {"run_id": run_id, "events": log, "approval_signature_valid": verify_signature(a) if a and a["decision"] else None}


@app.get("/metrics")
def metrics(p=Depends(principal)):
    return summary(con())


@app.get("/", response_class=HTMLResponse)
@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    from .dashboard import render
    return render(summary(con()), con())
