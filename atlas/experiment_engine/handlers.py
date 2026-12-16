"""Task handlers. Each computes outside any transaction, then commits everything it produced
(artifacts, rows, metrics, events) in one transaction through ``TaskQueue.commit_success``."""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from atlas.contracts import EventKind, MetricRecord, MetricScope, MissionContract, Sensitivity, TaskKind
from atlas.coordinator.events import emit
from atlas.data_engine.splits import SplitError, build_split, labels
from atlas.evaluation.compare import compare, eligibility
from atlas.evaluation.holdout import HoldoutAccessDenied, open_holdout
from atlas.evaluation.metrics import GroupBootstrap, metric_records, paired_delta
from atlas.evaluation.weights import model_weights
from atlas.evidence.reproduce import environment_fingerprint
from atlas.experiment_engine.adapters import AdapterError, get_adapter
from atlas.feature_engine import FeaturePlan, build_preprocessor, fitted_summary, plan_features
from atlas.metadata import dumps, new_id, utcnow

if TYPE_CHECKING:
    from atlas.service import Atlas


class TaskFailure(Exception):
    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


NON_RETRYABLE = (SplitError, AdapterError, HoldoutAccessDenied, TaskFailure)


def _fault_point(task: dict[str, Any], point: str) -> None:
    """Fault injection for recovery tests: ATLAS_FAULT=<point>:<task name> kills the process on attempt 1.
    Honored only when ATLAS_ENV is test or ci, so a stray variable cannot crash a local workstation run."""
    if os.environ.get("ATLAS_ENV") not in {"test", "ci"}:
        return
    spec = os.environ.get("ATLAS_FAULT", "")
    if spec == f"{point}:{task['name']}" and task["attempt"] == 1:
        os._exit(137)


# --------------------------------------------------------------------- shared loading


class RunContext:
    def __init__(self, atlas: Atlas, run_id: str):
        self.atlas = atlas
        db = atlas.db
        self.run = db.one("SELECT * FROM runs WHERE id = ?", (run_id,))
        mv = db.one("SELECT * FROM mission_versions WHERE id = ?", (self.run["mission_version_id"],))
        self.mission_version_id = mv["id"]
        self.mission = MissionContract.model_validate_json(mv["contract_json"])
        self.dataset_version = db.one(
            "SELECT * FROM dataset_versions WHERE id = ?", (mv["dataset_version_id"],)
        )
        self.project_id = self.run["project_id"]

    def frame(self) -> pd.DataFrame:
        return self.atlas.load_frame(self.dataset_version["id"])

    def profile(self) -> dict[str, Any]:
        row = self.atlas.db.one(
            "SELECT artifact_id FROM profiles WHERE mission_version_id = ? ORDER BY created_at DESC LIMIT 1",
            (self.mission_version_id,),
        )
        if row is None:
            raise TaskFailure("no profile for this mission version; investigate first")
        return self.atlas.store.get_json(row["artifact_id"])

    def split_row(self) -> Any:
        res = self.atlas.db.one(
            "SELECT result_json FROM tasks WHERE run_id = ? AND name = 'split'", (self.run["id"],)
        )
        split_id = json.loads(res["result_json"])["split_id"]
        return self.atlas.db.one("SELECT * FROM splits WHERE id = ?", (split_id,))

    def feature_plan(self) -> FeaturePlan:
        return plan_features(self.mission, self.profile())


def _insert_metrics(conn, trial_id: str, records: list[MetricRecord]) -> list[str]:
    ids = []
    for m in records:
        mid = new_id("met")
        conn.execute(
            """INSERT INTO metrics(id, trial_id, name, definition, value, scope, fold, sample_count, positive_count,
                                   ci_low, ci_high, ci_method, note) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                mid,
                trial_id,
                m.name,
                m.definition,
                m.value,
                m.scope.value,
                m.fold,
                m.sample_count,
                m.positive_count,
                m.ci_low,
                m.ci_high,
                m.ci_method,
                m.note,
            ),
        )
        ids.append(mid)
    return ids


def _predictions_hash(rows: np.ndarray, y: np.ndarray, p: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(rows, dtype=np.int64).tobytes())
    h.update(np.asarray(y, dtype=np.int64).tobytes())
    h.update(np.asarray(p, dtype=np.float64).tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------- split


def handle_split(atlas: Atlas, task: dict[str, Any], worker_id: str) -> dict[str, Any]:
    ctx = RunContext(atlas, task["run_id"])
    df = ctx.frame()
    dv_hash = ctx.dataset_version["content_hash"]
    result = build_split(df, ctx.mission, dv_hash)
    manifest = result["manifest"]
    if manifest["blocking_failures"]:
        raise TaskFailure(f"split checks failed: {', '.join(manifest['blocking_failures'])}")

    def write(conn) -> dict[str, Any]:
        existing = conn.execute(
            "SELECT * FROM splits WHERE mission_version_id = ? AND scope_hash = ?",
            (ctx.mission_version_id, manifest["scope_hash"]),
        ).fetchone()
        if existing is not None:
            stored = atlas.store.get_json(existing["indices_artifact_id"])
            if stored != result["indices"]:
                raise TaskFailure(
                    "a frozen split with this scope exists but its indices differ; refusing to continue"
                )
            return {"split_id": existing["id"], "reused": True}
        common = {"project_id": ctx.project_id, "run_id": task["run_id"], "producer_task": task["id"]}
        src = [(ctx.dataset_version["source_artifact_id"], "split_of")]
        man_id = atlas.store.put_json(
            conn, manifest, type="split_manifest", sensitivity=Sensitivity.AGGREGATE, parents=src, **common
        )
        idx_id = atlas.store.put_json(
            conn,
            result["indices"],
            type="split_indices",
            sensitivity=Sensitivity.INTERNAL,
            parents=[(man_id, "indices_of")],
            **common,
        )
        hold_id = atlas.store.put_json(
            conn,
            result["holdout"],
            type="split_holdout",
            sensitivity=Sensitivity.INTERNAL,
            parents=[(man_id, "holdout_of")],
            meta={"protected": True},
            **common,
        )
        split_id = new_id("split")
        conn.execute(
            """INSERT INTO splits(id, project_id, dataset_version_id, mission_version_id, strategy, seed, scope_hash,
                                  manifest_artifact_id, indices_artifact_id, holdout_artifact_id, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (
                split_id,
                ctx.project_id,
                ctx.dataset_version["id"],
                ctx.mission_version_id,
                manifest["strategy"],
                manifest["seed"],
                manifest["scope_hash"],
                man_id,
                idx_id,
                hold_id,
                utcnow(),
            ),
        )
        return {"split_id": split_id, "reused": False, "manifest_artifact_id": man_id}

    return atlas.queue.commit_success(task, worker_id, write)


# --------------------------------------------------------------------- trial


def _fit_predict(
    adapter_name: str,
    params: dict,
    seed: int,
    plan: FeaturePlan,
    X: pd.DataFrame,
    y: np.ndarray,
    fit_idx: np.ndarray,
    score_idx: np.ndarray,
):
    adapter = get_adapter(adapter_name)
    pipe = adapter.build(params, build_preprocessor(plan), seed)
    pipe.fit(X.iloc[fit_idx], y[fit_idx])
    p = pipe.predict_proba(X.iloc[score_idx])[:, 1]
    return pipe, p


def handle_trial(atlas: Atlas, task: dict[str, Any], worker_id: str) -> dict[str, Any]:
    spec = json.loads(task["spec_json"])
    ctx = RunContext(atlas, task["run_id"])
    adapter = get_adapter(spec["adapter"])
    params = adapter.validate_params(spec.get("params", {}))
    seed = int(spec["seed"])
    df = ctx.frame()
    split = ctx.split_row()
    indices = atlas.store.get_json(split["indices_artifact_id"])
    plan = ctx.feature_plan()
    y_series = labels(df, ctx.mission)
    y = y_series.fillna(-1).astype(int).to_numpy()
    X = df[plan.input_columns]
    groups = df[ctx.mission.entity_key].astype(str).to_numpy()

    t0 = time.perf_counter()
    records: list[MetricRecord] = []
    for k, fold in enumerate(indices["folds"]):
        fit_idx, score_idx = np.array(fold["fit"]), np.array(fold["score"])
        _, p = _fit_predict(spec["adapter"], params, seed, plan, X, y, fit_idx, score_idx)
        records += metric_records(y[score_idx], p, MetricScope.CV_FOLD, fold=k)

    train_idx, val_idx = np.array(indices["train"]), np.array(indices["validation"])
    pipe, p_val = _fit_predict(spec["adapter"], params, seed, plan, X, y, train_idx, val_idx)
    _fault_point(task, "after_fit")
    boot = GroupBootstrap(groups[val_idx], n_resamples=atlas.n_resamples, seed=seed)
    records += metric_records(
        y[val_idx],
        p_val,
        MetricScope.VALIDATION,
        resamples=boot.indices(),
        ci_label=f"entity bootstrap over {ctx.mission.entity_key}",
    )
    duration = time.perf_counter() - t0
    weights = model_weights(
        pipe, spec["adapter"], plan, X.iloc[val_idx], y[val_idx], ctx.mission.metric.name, seed
    )
    fitted = fitted_summary(pipe.named_steps["features"])
    pred_hash = _predictions_hash(val_idx, y[val_idx], p_val)
    split_manifest = atlas.store.get_json(split["manifest_artifact_id"])

    manifest = {
        "kind": "trial_reproducibility_manifest",
        "schema_version": 1,
        "run_id": task["run_id"],
        "task": {"id": task["id"], "name": task["name"], "attempt": task["attempt"]},
        "mission": {
            "mission_version_id": ctx.mission_version_id,
            "version": ctx.mission.version,
            "target": ctx.mission.target,
        },
        "dataset": {
            "dataset_version_id": ctx.dataset_version["id"],
            "content_hash": ctx.dataset_version["content_hash"],
            "source_artifact_id": ctx.dataset_version["source_artifact_id"],
            "parser": json.loads(ctx.dataset_version["parser_json"]),
        },
        "split": {
            "split_id": split["id"],
            "scope_hash": split["scope_hash"],
            "manifest_artifact_id": split["manifest_artifact_id"],
            "strategy": split_manifest["strategy"],
            "roles": split_manifest["roles"],
        },
        "feature_plan": plan.model_dump(mode="json"),
        "feature_plan_hash": plan.content_hash(),
        "fitted_preprocessing": fitted,
        "adapter": spec["adapter"],
        "adapter_version": adapter.version,
        "params": params,
        "seed": seed,
        "deterministic": True,
        "determinism_note": "fixed seeds, single-threaded lbfgs; exact equality expected on the same platform and package versions",
        "metrics": {
            f"{m.scope.value}:{m.name}" + (f":fold{m.fold}" if m.fold is not None else ""): m.value
            for m in records
        },
        "predictions_hash": pred_hash,
        "weights": weights,
        "timing": {"duration_s": round(duration, 4), "finished_at": utcnow()},
        "environment": environment_fingerprint(),
        "reproduces_trial_id": spec.get("reproduces_trial_id"),
    }
    preds = pd.DataFrame({"row": val_idx, "y": y[val_idx], "p": p_val, "group": groups[val_idx]})

    def write(conn) -> dict[str, Any]:
        trial_id = new_id("trial")
        common = {"project_id": ctx.project_id, "run_id": task["run_id"]}
        src = ctx.dataset_version["source_artifact_id"]
        model_id = atlas.store.put_model(
            conn,
            pipe,
            producer_task=task["id"],
            sensitivity=Sensitivity.INTERNAL,
            parents=[(src, "trained_on"), (split["indices_artifact_id"], "split")],
            meta={"adapter": spec["adapter"], "feature_plan_hash": plan.content_hash()},
            **common,
        )
        pred_id = atlas.store.put_frame(
            conn,
            preds,
            type="validation_predictions",
            sensitivity=Sensitivity.INTERNAL,
            producer_task=task["id"],
            parents=[(model_id, "predicted_by")],
            **common,
        )
        manifest["trial_id"] = trial_id
        manifest["artifacts"] = {"model_package": model_id, "validation_predictions": pred_id}
        man_id = atlas.store.put_json(
            conn,
            manifest,
            type="trial_manifest",
            sensitivity=Sensitivity.AGGREGATE,
            producer_task=task["id"],
            parents=[
                (model_id, "describes"),
                (pred_id, "describes"),
                (split["manifest_artifact_id"], "split"),
            ],
            **common,
        )
        conn.execute(
            """INSERT INTO trials(id, run_id, task_id, trial_key, split_id, feature_plan_hash, adapter, params_json, seed,
                                  status, duration_s, manifest_artifact_id, model_artifact_id, predictions_artifact_id,
                                  reproduces_trial_id, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                trial_id,
                task["run_id"],
                task["id"],
                f"{task['run_id']}:{task['name']}",
                split["id"],
                plan.content_hash(),
                spec["adapter"],
                dumps(params),
                seed,
                "succeeded",
                round(duration, 4),
                man_id,
                model_id,
                pred_id,
                spec.get("reproduces_trial_id"),
                utcnow(),
            ),
        )
        metric_ids = _insert_metrics(conn, trial_id, records)
        emit(
            conn,
            project_id=ctx.project_id,
            run_id=task["run_id"],
            kind=EventKind.TRIAL_COMPLETED,
            source="ml_worker",
            correlation_id=trial_id,
            payload={
                "trial_id": trial_id,
                "adapter": spec["adapter"],
                "status": "succeeded",
                "metric_ids": metric_ids,
                "artifact_ids": [model_id, pred_id, man_id],
            },
        )
        return {"trial_id": trial_id, "manifest_artifact_id": man_id}

    return atlas.queue.commit_success(task, worker_id, write)


# --------------------------------------------------------------------- evaluate


def _model_choice(atlas: Atlas, ctx: RunContext, result: dict[str, Any], predictions: dict) -> dict[str, Any]:
    """Best model overall against the best of each other model type, on the comparison's own resamples."""
    from atlas.model_advice import choice_verdict

    primary = ctx.mission.metric.name
    board = [r for r in result["leaderboard"] if r["trial_id"] != result.get("baseline_trial_id")]
    firsts: dict[str, str] = {}
    for r in board:
        firsts.setdefault(r["adapter"], r["trial_id"])
    paired: dict[str, dict[str, Any]] = {}
    if len(firsts) > 1:
        best_id = next(iter(firsts.values()))
        bp = predictions[best_id]
        resamples = GroupBootstrap(
            bp["groups"], n_resamples=atlas.n_resamples, seed=ctx.mission.validation.seed
        ).indices()
        for tid in list(firsts.values())[1:]:
            op = predictions[tid]
            if np.array_equal(op["row"], bp["row"]):
                paired[tid] = paired_delta(primary, bp["y"], bp["p"], op["p"], resamples)
    return choice_verdict(result, paired)


def handle_evaluate(atlas: Atlas, task: dict[str, Any], worker_id: str) -> dict[str, Any]:
    ctx = RunContext(atlas, task["run_id"])
    eligible, ineligible = eligibility(atlas.db, task["run_id"])
    metrics_by_trial = {
        t["id"]: [dict(r) for r in atlas.db.all("SELECT * FROM metrics WHERE trial_id = ?", (t["id"],))]
        for t in eligible
    }
    predictions = {}
    for t in eligible:
        f = atlas.store.get_frame(t["predictions_artifact_id"])
        predictions[t["id"]] = {
            "row": f["row"].to_numpy(),
            "y": f["y"].to_numpy(),
            "p": f["p"].to_numpy(),
            "groups": f["group"].to_numpy(),
        }
    result = compare(
        mission=ctx.mission,
        eligible=eligible,
        ineligible=ineligible,
        metrics_by_trial=metrics_by_trial,
        predictions=predictions,
        n_resamples=atlas.n_resamples,
    )
    result["run_id"] = task["run_id"]
    result["mission_version_id"] = ctx.mission_version_id
    result["model_choice"] = _model_choice(atlas, ctx, result, predictions)

    def write(conn) -> dict[str, Any]:
        art = atlas.store.put_json(
            conn,
            result,
            type="evaluation",
            sensitivity=Sensitivity.AGGREGATE,
            project_id=ctx.project_id,
            run_id=task["run_id"],
            producer_task=task["id"],
            parents=[(t["manifest_artifact_id"], "evaluates") for t in eligible],
        )
        outcome = "awaiting_selection" if result["recommended_trial_id"] else "no_candidate_beat_baseline"
        conn.execute("UPDATE runs SET outcome = ? WHERE id = ?", (outcome, task["run_id"]))
        emit(
            conn,
            project_id=ctx.project_id,
            run_id=task["run_id"],
            kind=EventKind.EVALUATION_COMPLETED,
            source="evaluation",
            payload={
                "evaluation_artifact_id": art,
                "recommended_trial_id": result["recommended_trial_id"],
                "eligible_count": len(eligible),
            },
        )
        return {"evaluation_artifact_id": art, "recommended_trial_id": result["recommended_trial_id"]}

    return atlas.queue.commit_success(task, worker_id, write)


# --------------------------------------------------------------------- final test


def handle_final_test(atlas: Atlas, task: dict[str, Any], worker_id: str) -> dict[str, Any]:
    ctx = RunContext(atlas, task["run_id"])
    lock = atlas.db.one("SELECT * FROM selection_locks WHERE run_id = ?", (task["run_id"],))
    protocol = json.loads(lock["protocol_json"])
    holdout = open_holdout(
        atlas.db,
        atlas.store,
        run_id=task["run_id"],
        requester_kind=TaskKind.FINAL_TEST,
        actor=f"task:{task['id']}",
    )
    df = ctx.frame()
    split = atlas.db.one("SELECT * FROM splits WHERE id = ?", (protocol["split_id"],))
    indices = atlas.store.get_json(split["indices_artifact_id"])
    plan = FeaturePlan.model_validate(protocol["feature_plan"])
    if plan.content_hash() != protocol["feature_plan_hash"]:
        raise TaskFailure("feature plan does not match the locked protocol")
    y = labels(df, ctx.mission).fillna(-1).astype(int).to_numpy()
    X = df[plan.input_columns]
    groups = df[ctx.mission.entity_key].astype(str).to_numpy()
    fit_idx = np.concatenate([np.array(indices["train"]), np.array(indices["validation"])])
    hold_idx = np.array(holdout["holdout"])

    t0 = time.perf_counter()
    fitted: dict[str, tuple[Any, np.ndarray]] = {}
    for role, cand in (("selected", protocol["candidate"]), ("baseline", protocol["baseline"])):
        pipe, p = _fit_predict(cand["adapter"], cand["params"], cand["seed"], plan, X, y, fit_idx, hold_idx)
        fitted[role] = (pipe, p)
    boot = GroupBootstrap(groups[hold_idx], n_resamples=atlas.n_resamples, seed=protocol["candidate"]["seed"])
    resamples = boot.indices()
    label = f"entity bootstrap over {ctx.mission.entity_key}"
    recs = {
        role: metric_records(y[hold_idx], p, MetricScope.HOLDOUT, resamples=resamples, ci_label=label)
        for role, (_, p) in fitted.items()
    }
    primary = ctx.mission.metric.name
    delta = paired_delta(primary, y[hold_idx], fitted["selected"][1], fitted["baseline"][1], resamples)
    duration = time.perf_counter() - t0
    summary = {
        "kind": "final_evaluation",
        "lock_id": lock["id"],
        "protocol_hash": lock["protocol_hash"],
        "fit_rows": int(len(fit_idx)),
        "holdout_rows": int(len(hold_idx)),
        "holdout_positives": int(y[hold_idx].sum()),
        "primary_metric": primary,
        "selected": {
            m.name: {"value": m.value, "ci_low": m.ci_low, "ci_high": m.ci_high} for m in recs["selected"]
        },
        "baseline": {
            m.name: {"value": m.value, "ci_low": m.ci_low, "ci_high": m.ci_high} for m in recs["baseline"]
        },
        "selected_vs_baseline": delta,
        "duration_s": round(duration, 4),
        "statement": "evaluated once under the locked protocol; this holdout is now spent for unbiased claims about this run",
        "environment": environment_fingerprint(),
    }

    def write(conn) -> dict[str, Any]:
        common = {"project_id": ctx.project_id, "run_id": task["run_id"]}
        trial_ids = {}
        for role, (pipe, p) in fitted.items():
            cand = protocol["candidate"] if role == "selected" else protocol["baseline"]
            model_id = atlas.store.put_model(
                conn,
                pipe,
                producer_task=task["id"],
                sensitivity=Sensitivity.INTERNAL,
                parents=[(split["indices_artifact_id"], "split")],
                meta={"adapter": cand["adapter"], "role": role, "refit_on": "train+validation"},
                **common,
            )
            pred_id = atlas.store.put_frame(
                conn,
                pd.DataFrame({"row": hold_idx, "y": y[hold_idx], "p": p, "group": groups[hold_idx]}),
                type="holdout_predictions",
                sensitivity=Sensitivity.INTERNAL,
                producer_task=task["id"],
                parents=[(model_id, "predicted_by"), (split["holdout_artifact_id"], "holdout")],
                **common,
            )
            tid = new_id("trial")
            conn.execute(
                """INSERT INTO trials(id, run_id, task_id, trial_key, split_id, feature_plan_hash, adapter, params_json, seed,
                                      status, duration_s, model_artifact_id, predictions_artifact_id, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    tid,
                    task["run_id"],
                    task["id"],
                    f"final:{lock['id']}:{role}",
                    split["id"],
                    plan.content_hash(),
                    cand["adapter"],
                    dumps(cand["params"]),
                    cand["seed"],
                    "final_evaluated",
                    round(duration, 4),
                    model_id,
                    pred_id,
                    utcnow(),
                ),
            )
            _insert_metrics(conn, tid, recs[role])
            trial_ids[role] = tid
        summary["final_trial_ids"] = trial_ids
        art = atlas.store.put_json(
            conn,
            summary,
            type="final_evaluation",
            sensitivity=Sensitivity.AGGREGATE,
            producer_task=task["id"],
            parents=[(split["holdout_artifact_id"], "evaluated_on")],
            **common,
        )
        cur = conn.execute(
            "UPDATE selection_locks SET final_evaluated_at = ?, final_trial_id = ? WHERE id = ? AND final_evaluated_at IS NULL",
            (utcnow(), trial_ids["selected"], lock["id"]),
        )
        if cur.rowcount != 1:
            raise TaskFailure("selection lock already evaluated")
        mids = [
            r["id"]
            for r in conn.execute("SELECT id FROM metrics WHERE trial_id = ?", (trial_ids["selected"],))
        ]
        emit(
            conn,
            project_id=ctx.project_id,
            run_id=task["run_id"],
            kind=EventKind.FINALTEST_COMPLETED,
            source="evaluation",
            payload={"lock_id": lock["id"], "trial_id": trial_ids["selected"], "metric_ids": mids},
        )
        return {"final_evaluation_artifact_id": art, "trial_ids": trial_ids}

    return atlas.queue.commit_success(task, worker_id, write)


HANDLERS = {
    TaskKind.SPLIT: handle_split,
    TaskKind.TRIAL: handle_trial,
    TaskKind.EVALUATE: handle_evaluate,
    TaskKind.FINAL_TEST: handle_final_test,
}
