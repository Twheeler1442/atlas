"""HTTP API (spec 15.3, Phase 0-2 subset) and the command center page.

Localhost only, single user, no authentication in this release (settings refuse any other bind address).
The backend enforces every rule; the page's disabled buttons are a convenience, not a control.
"""

from __future__ import annotations

import asyncio
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

from atlas.contracts import Disposition, Sensitivity
from atlas.coordinator.events import read_events
from atlas.evaluation.holdout import HoldoutAccessDenied
from atlas.evidence.report import run_report
from atlas.service import Atlas, CommandRejected, IngestionError

WEB = Path(__file__).resolve().parent.parent / "web"

app = FastAPI(title="ATLAS", version="0.2.0", docs_url="/api/docs", openapi_url="/api/openapi.json")
app.mount("/static", StaticFiles(directory=WEB), name="static")


@lru_cache(maxsize=1)
def atlas() -> Atlas:
    return Atlas()


def _err(status: int, code: str, detail: Any) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": code, "detail": detail})


@app.exception_handler(CommandRejected)
async def _rejected(_: Request, exc: CommandRejected) -> JSONResponse:
    return _err(409, "command_rejected", exc.reasons)


@app.exception_handler(IngestionError)
async def _ingest(_: Request, exc: IngestionError) -> JSONResponse:
    return _err(422, exc.code, exc.message)


@app.exception_handler(KeyError)
async def _missing(_: Request, exc: KeyError) -> JSONResponse:
    return _err(404, "not_found", str(exc).strip("'"))


@app.exception_handler(ValidationError)
async def _invalid(_: Request, exc: ValidationError) -> JSONResponse:
    return _err(422, "invalid", json.loads(exc.json()))


@app.exception_handler(HoldoutAccessDenied)
async def _denied(_: Request, exc: HoldoutAccessDenied) -> JSONResponse:
    return _err(403, "holdout_access_denied", str(exc))


# ---------------------------------------------------------------- page


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB / "index.html")


@app.get("/api/v1/health")
def health() -> dict[str, Any]:
    import os

    a = atlas()
    a.db.one("SELECT 1")
    in_codespace = os.environ.get("CODESPACES") == "true"
    return {
        "status": "healthy",
        "version": app.version,
        "llm_provider": a.settings.llm_provider,
        "location": "codespace" if in_codespace else "local",
        "location_label": "GitHub Codespace (runs in GitHub's cloud, in your account)"
        if in_codespace
        else "This computer",
        "storage": str(Path(a.settings.data_root).resolve().parent),
        "show_rows": a.settings.show_rows,
    }


# ---------------------------------------------------------------- projects and data


class ProjectIn(BaseModel):
    name: str


@app.post("/api/v1/projects", status_code=201)
def create_project(body: ProjectIn) -> dict[str, Any]:
    return atlas().project(atlas().ensure_project(body.name))


@app.get("/api/v1/projects")
def list_projects() -> list[dict[str, Any]]:
    return [
        dict(r)
        for r in atlas().db.all("SELECT * FROM projects WHERE archived_at IS NULL ORDER BY created_at")
    ]


@app.get("/api/v1/projects/{project_id}")
def get_project(project_id: str) -> dict[str, Any]:
    a = atlas()
    p = a.project(project_id)
    p["missions"] = [
        dict(r)
        for r in a.db.all(
            """SELECT mv.id, m.name, mv.version, mv.dataset_version_id, mv.change_reason, mv.created_at
               FROM mission_versions mv JOIN missions m ON m.id = mv.mission_id WHERE m.project_id = ? ORDER BY mv.created_at""",
            (project_id,),
        )
    ]
    p["datasets"] = [
        dict(r)
        for r in a.db.all(
            "SELECT id, filename, content_hash, n_rows, n_columns, created_at FROM dataset_versions WHERE project_id = ? ORDER BY created_at",
            (project_id,),
        )
    ]
    return p


@app.post("/api/v1/datasets", status_code=201)
async def upload_dataset(project_id: str = Form(...), file: UploadFile = File(...)) -> dict[str, Any]:
    a = atlas()
    limit = a.settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise IngestionError("too_large", f"upload exceeds {a.settings.max_upload_mb} MB")
    a.project(project_id)
    dv = a.ingest(project_id, file.filename or "", data)
    return {k: dv[k] for k in ("id", "content_hash", "n_rows", "n_columns", "filename", "duplicate_of")}


@app.get("/api/v1/datasets/{dataset_version_id}")
def get_dataset(dataset_version_id: str) -> dict[str, Any]:
    row = atlas().db.one("SELECT * FROM dataset_versions WHERE id = ?", (dataset_version_id,))
    if row is None:
        raise KeyError(dataset_version_id)
    out = dict(row)
    out["schema"] = json.loads(out.pop("schema_json"))
    out["parser"] = json.loads(out.pop("parser_json"))
    return out


@app.get("/api/v1/missions/{mission_version_id}/profile")
def get_profile(mission_version_id: str) -> dict[str, Any]:
    a = atlas()
    row = a.db.one(
        "SELECT artifact_id FROM profiles WHERE mission_version_id = ? ORDER BY created_at DESC LIMIT 1",
        (mission_version_id,),
    )
    if row is None:
        raise KeyError(f"no profile for {mission_version_id}")
    return a.store.get_json(row["artifact_id"])


# ---------------------------------------------------------------- missions and findings


class MissionIn(BaseModel):
    project_id: str
    contract: dict[str, Any]
    reason: str = "created through the API"
    actor: str = "user:api"


@app.post("/api/v1/missions", status_code=201)
def create_mission(body: MissionIn) -> dict[str, Any]:
    return atlas().create_mission_version(
        body.project_id, body.contract, created_by=body.actor, reason=body.reason
    )


@app.get("/api/v1/missions/{mission_version_id}")
def get_mission(mission_version_id: str) -> dict[str, Any]:
    return atlas().mission_version(mission_version_id)


@app.post("/api/v1/missions/{mission_version_id}/investigate")
def investigate(mission_version_id: str) -> dict[str, Any]:
    return atlas().investigate(mission_version_id)


@app.get("/api/v1/missions/{mission_version_id}/findings")
def findings(mission_version_id: str) -> list[dict[str, Any]]:
    return atlas().findings(mission_version_id)


@app.post("/api/v1/findings/{finding_id}/disposition")
def dispose(finding_id: str, body: Disposition) -> dict[str, Any]:
    return atlas().disposition(finding_id, body)


class ActorIn(BaseModel):
    actor: str = "user:api"


@app.post("/api/v1/missions/{mission_version_id}/versions", status_code=201)
def apply_findings(mission_version_id: str, body: ActorIn) -> dict[str, Any]:
    mv = atlas().apply_accepted_findings(mission_version_id, actor=body.actor)
    if mv is None:
        raise CommandRejected("no accepted finding changes the contract")
    return mv


# ---------------------------------------------------------------- guided analysis (browser first run)


@app.post("/api/v1/analyses/upload", status_code=201)
async def analysis_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    from atlas import analysis

    data = await file.read()
    return analysis.start_upload(atlas(), file.filename or "", data)


@app.post("/api/v1/analyses/sample", status_code=201)
def analysis_sample() -> dict[str, Any]:
    from atlas import analysis

    return analysis.start_sample(atlas())


@app.get("/api/v1/datasets/{dataset_version_id}/preview")
def dataset_preview(dataset_version_id: str) -> dict[str, Any]:
    from atlas import analysis

    return analysis.preview(atlas(), dataset_version_id)


class AnalysisIn(BaseModel):
    dataset_version_id: str
    target: str
    id: str
    date: str
    positive_label: str | None = None
    horizon_days: int = 30
    split: str = "temporal"
    metric: str = "average_precision"
    models: list[str] | None = None
    exclude: list[str] | None = None
    date_features: bool = True
    name: str | None = None
    actor: str = "user:command-center"


@app.post("/api/v1/analyses", status_code=201)
def create_analysis(body: AnalysisIn) -> dict[str, Any]:
    from atlas import analysis

    return analysis.create_analysis(atlas(), body.model_dump(), actor=body.actor)


@app.post("/api/v1/projects/{project_id}/archive")
def archive_project(project_id: str) -> dict[str, Any]:
    from atlas import analysis

    return analysis.discard(atlas(), project_id)


@app.get("/api/v1/missions/{mission_version_id}/changes")
def mission_changes(mission_version_id: str) -> dict[str, Any]:
    from atlas import analysis

    return analysis.version_changes(atlas(), mission_version_id)


@app.get("/api/v1/trials/{trial_id}/capacity")
def trial_capacity(trial_id: str) -> dict[str, Any]:
    from atlas import analysis

    return analysis.capacity(atlas(), trial_id)


@app.get("/api/v1/runs/{run_id}/export")
def run_export(run_id: str) -> JSONResponse:
    from atlas import analysis

    return JSONResponse(
        analysis.export(atlas(), run_id),
        headers={"Content-Disposition": f'attachment; filename="atlas_{run_id}.json"'},
    )


# ---------------------------------------------------------------- explore, models and variables


@lru_cache(maxsize=4)
def _frame(dataset_version_id: str):
    # dataset versions are immutable, so a cached frame can never go stale
    return atlas().load_frame(dataset_version_id)


@app.get("/api/v1/datasets/{dataset_version_id}/rows")
def dataset_rows(
    dataset_version_id: str,
    offset: int = 0,
    limit: int = Query(default=50, le=200),
    sort: str | None = None,
    desc: bool = False,
    q: str | None = None,
    column: str | None = None,
    mission_version_id: str | None = None,
    filter_column: str | None = None,
    filter_value: str | None = None,
    filter_min: float | None = None,
    filter_max: float | None = None,
    filter_max_inclusive: bool = True,
    role: str | None = None,
) -> dict[str, Any]:
    """Rows of a dataset version. With a mission version, each row carries its split role and outcomes in
    validation and final-test rows stay sealed until they have been used."""
    from atlas.data_engine.explore import rows

    a = atlas()
    if not a.settings.show_rows:
        raise HTTPException(status_code=403, detail="row viewing is turned off (ATLAS_SHOW_ROWS=false)")
    roles, sealed, target = None, (), None
    if mission_version_id:
        c = a.contract(mission_version_id)
        if c.dataset_version_id != dataset_version_id:
            raise CommandRejected("that mission version uses a different dataset version")
        roles, sealed, target = (
            a.split_roles(mission_version_id),
            a.sealed_roles(mission_version_id),
            c.target,
        )
    return rows(
        _frame(dataset_version_id),
        offset=offset,
        limit=limit,
        sort=sort,
        desc=desc,
        q=q,
        column=column,
        roles=roles,
        masked_roles=sealed if roles is not None else (),
        target=target,
        filter_column=filter_column,
        filter_value=filter_value,
        filter_min=filter_min,
        filter_max=filter_max,
        filter_max_inclusive=filter_max_inclusive,
        role=role,
    )


@lru_cache(maxsize=8)
def _columns(dataset_version_id: str, mission_version_id: str | None) -> dict[str, Any]:
    from atlas.data_engine.explore import column_summaries

    a = atlas()
    mission = a.contract(mission_version_id) if mission_version_id else None
    mask = a.train_mask(mission_version_id) if mission_version_id else None
    return column_summaries(_frame(dataset_version_id), mission, train_mask=mask)


@app.get("/api/v1/datasets/{dataset_version_id}/columns")
def dataset_columns(dataset_version_id: str, mission_version_id: str | None = None) -> dict[str, Any]:
    return _columns(dataset_version_id, mission_version_id)


@app.get("/api/v1/missions/{mission_version_id}/readiness")
def readiness(mission_version_id: str) -> dict[str, Any]:
    return atlas().readiness(mission_version_id)


@app.get("/api/v1/missions/{mission_version_id}/split")
def split_preview(mission_version_id: str) -> dict[str, Any]:
    return atlas().split_preview(mission_version_id)


@app.get("/api/v1/missions/{mission_version_id}/advice")
def model_advice(mission_version_id: str) -> dict[str, Any]:
    return atlas().advise_models(mission_version_id)


@app.get("/api/v1/missions/{mission_version_id}/variables")
def mission_variables(mission_version_id: str) -> dict[str, Any]:
    return atlas().variables(mission_version_id)


class ReviseIn(BaseModel):
    actor: str = "user:api"
    models: list[str] | None = None
    drop: list[str] | None = None
    keep: list[str] | None = None
    date_features: bool | None = None


@app.post("/api/v1/missions/{mission_version_id}/revise", status_code=201)
def revise_mission(mission_version_id: str, body: ReviseIn) -> dict[str, Any]:
    return atlas().revise(
        mission_version_id,
        actor=body.actor,
        models=body.models,
        drop=body.drop,
        keep=body.keep,
        date_features=body.date_features,
    )


def _spawn_worker(run_id: str) -> bool:
    """Start an out-of-process worker for this run, as `atlas run --work` does. Off in tests."""
    import subprocess
    import sys

    from atlas.cli import _worker_env

    if atlas().settings.env == "test":
        return False
    root = Path(__file__).resolve().parent.parent.parent
    subprocess.Popen(
        [sys.executable, "-m", "apps.worker.main", "--until-idle", "--run", run_id],
        cwd=root,
        env=_worker_env(root),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    return True


class TrainIn(BaseModel):
    actor: str = "user:api"


@app.post("/api/v1/missions/{mission_version_id}/train", status_code=201)
def train(mission_version_id: str, body: TrainIn) -> dict[str, Any]:
    ready = atlas().readiness(mission_version_id)
    if not ready["ready_to_train"]:
        reasons = ready["reasons"] or (
            [f"run {ready['active_run']['id']} is still {ready['active_run']['state']}"]
            if ready["active_run"]
            else []
        )
        raise CommandRejected(reasons or ["not ready to train"])
    out = atlas().start_run(mission_version_id, actor=body.actor, approve_plan=True)
    run = out["run"]
    if run["state"] == "blocked" or out.get("blocked_reasons"):
        raise CommandRejected(out.get("blocked_reasons") or ["the run was blocked"])
    out["worker_started"] = _spawn_worker(run["id"])
    return out


@app.get("/api/v1/runs/{run_id}/weights")
def run_weights(run_id: str) -> dict[str, Any]:
    """What the best model of each type relies on (permutation importance, coefficients, tree importance)."""
    a = atlas()
    snap = a.run_snapshot(run_id)
    ev = snap.get("evaluation")
    if not ev:
        raise CommandRejected("this run has no evaluation yet")
    best: dict[str, dict[str, Any]] = {}
    for r in ev["leaderboard"]:
        if r["adapter"] != "prior_baseline":
            best.setdefault(r["adapter"], r)
    out = []
    for adapter, r in best.items():
        t = a.db.one("SELECT manifest_artifact_id, params_json FROM trials WHERE id = ?", (r["trial_id"],))
        m = a.store.get_json(t["manifest_artifact_id"])
        out.append(
            {
                "model": adapter,
                "trial_id": r["trial_id"],
                "params": json.loads(t["params_json"]),
                "weights": m.get("weights"),
                "derived": m["feature_plan"].get("derived", []),
            }
        )
    return {"run_id": run_id, "models": out, "model_choice": ev.get("model_choice")}


# ---------------------------------------------------------------- runs


class RunIn(BaseModel):
    mission_version_id: str
    approve_plan: bool = False
    actor: str = "user:api"


@app.post("/api/v1/runs", status_code=201)
def start_run(body: RunIn, idempotency_key: str | None = Header(default=None)) -> dict[str, Any]:
    return atlas().start_run(
        body.mission_version_id,
        actor=body.actor,
        approve_plan=body.approve_plan,
        idempotency_key=idempotency_key,
    )


@app.get("/api/v1/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    return atlas().run_snapshot(run_id)


@app.post("/api/v1/runs/{run_id}/approve")
def approve(run_id: str, body: ActorIn) -> dict[str, Any]:
    atlas().approve_plan(run_id, actor=body.actor)
    return atlas().run_snapshot(run_id)


@app.post("/api/v1/runs/{run_id}/cancel")
def cancel(run_id: str, body: ActorIn) -> dict[str, Any]:
    return atlas().cancel_run(run_id, actor=body.actor)


class LockIn(BaseModel):
    actor: str = "user:api"
    trial_id: str | None = None
    rationale: str = ""


@app.post("/api/v1/runs/{run_id}/selection")
def lock(run_id: str, body: LockIn) -> dict[str, Any]:
    out = atlas().lock_selection(run_id, actor=body.actor, trial_id=body.trial_id, rationale=body.rationale)
    out["worker_started"] = _spawn_worker(run_id)
    return out


@app.get("/api/v1/runs/{run_id}/report", response_class=StreamingResponse)
def report(run_id: str) -> StreamingResponse:
    text = run_report(atlas(), run_id)
    return StreamingResponse(
        iter([text]),
        media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="atlas_report_{run_id}.md"'},
    )


@app.get("/api/v1/trials/{trial_id}")
def trial(trial_id: str) -> dict[str, Any]:
    a = atlas()
    row = a.db.one("SELECT * FROM trials WHERE id = ?", (trial_id,))
    if row is None:
        raise KeyError(trial_id)
    out = dict(row)
    out["params"] = json.loads(out.pop("params_json"))
    out["metrics"] = a.trial_metrics(trial_id)
    out["manifest"] = a.store.get_json(row["manifest_artifact_id"]) if row["manifest_artifact_id"] else None
    return out


@app.post("/api/v1/trials/{trial_id}/reproduce", status_code=202)
def reproduce(trial_id: str, body: ActorIn) -> dict[str, Any]:
    run_id = atlas().reproduce(trial_id, actor=body.actor)
    started = _spawn_worker(run_id)
    return {
        "run_id": run_id,
        "worker_started": started,
        "note": "running" if started else "queued; start a worker",
    }


# ---------------------------------------------------------------- events and artifacts


@app.get("/api/v1/projects/{project_id}/events")
async def events(
    project_id: str,
    request: Request,
    after: int = Query(default=0, ge=0),
    run_id: str | None = None,
    once: bool = False,
    last_event_id: str | None = Header(default=None),
) -> StreamingResponse:
    """Server-Sent Events with cursor replay. Reconnect with Last-Event-ID (or ?after=) to resume
    exactly where the stream stopped; ``once=true`` returns the backlog and closes."""
    a = atlas()
    a.project(project_id)
    cursor = int(last_event_id) if last_event_id and last_event_id.isdigit() else after

    async def stream():
        nonlocal cursor
        yield "retry: 2000\n\n"
        while True:
            batch = read_events(a.db, project_id=project_id, after=cursor, run_id=run_id)
            for ev in batch:
                cursor = ev["sequence"]
                yield f"id: {ev['sequence']}\nevent: {ev['type']}\ndata: {json.dumps(ev)}\n\n"
            if once or await request.is_disconnected():
                return
            if not batch:
                yield ": keepalive\n\n"
            await asyncio.sleep(0.5)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})


@app.get("/api/v1/artifacts/{artifact_id}")
def artifact(artifact_id: str) -> dict[str, Any]:
    return atlas().store.manifest(artifact_id)


@app.get("/api/v1/artifacts/{artifact_id}/content")
def artifact_content(artifact_id: str) -> Any:
    a = atlas()
    row = a.store.row(artifact_id)
    if row["sensitivity"] != Sensitivity.AGGREGATE or row["media_type"] != "application/json":
        raise HTTPException(
            status_code=403, detail="only aggregate JSON artifacts are served; row-level artifacts stay local"
        )
    return a.store.get_json(artifact_id)
