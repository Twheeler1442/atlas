"""Upload -> investigate -> resolve -> train -> compare -> lock -> holdout -> reproduce, with real metrics."""

import os
import subprocess
import sys
import time

import numpy as np
import pytest

from atlas.evidence.report import run_report
from atlas.experiment_engine.worker import Worker
from atlas.service import Atlas
from tests.conftest import ACTOR, ROOT, make_settings, prepared_mission


def test_run_reaches_completion_with_full_lineage(completed):
    a, snap = completed["atlas"], completed["final"]
    assert snap["run"]["state"] == "completed"
    assert snap["run"]["outcome"] == "final_evaluation_recorded"
    assert {t["state"] for t in snap["tasks"]} == {"succeeded"}
    for t in snap["trials"]:
        if t["manifest_artifact_id"]:
            m = a.store.get_json(t["manifest_artifact_id"])
            assert m["dataset"]["content_hash"] and m["split"]["scope_hash"] and m["feature_plan_hash"]
            assert m["environment"]["packages"]["scikit-learn"]
            for aid in m["artifacts"].values():
                a.store.get_bytes(aid)  # every referenced artifact exists and verifies


def test_contract_v2_excludes_the_traps(completed):
    c = completed["mv2"]["contract"]
    assert {"termination_date", "save_desk_contact_30d", "record_id"} <= set(c["excluded_features"])
    assert "deduplicate" in completed["mv2"]["change_reason"]


def test_baseline_and_candidates_share_validation_rows(completed):
    a = completed["atlas"]
    ev = completed["evaluated"]["evaluation"]
    frames = {
        r["trial_id"]: a.store.get_frame(
            a.db.one("SELECT predictions_artifact_id FROM trials WHERE id = ?", (r["trial_id"],))[0]
        )
        for r in ev["leaderboard"]
    }
    rows = [f["row"].to_numpy() for f in frames.values()]
    assert all(np.array_equal(rows[0], r) for r in rows[1:])
    base = frames[ev["baseline_trial_id"]]
    # a prior-probability baseline scores AP equal to the validation positive rate
    base_ap = next(r for r in ev["leaderboard"] if r["trial_id"] == ev["baseline_trial_id"])["validation"][
        "average_precision"
    ]["value"]
    assert base_ap == pytest.approx(base["y"].mean())


def test_logistic_beats_baseline_with_a_clear_interval(completed):
    ev = completed["evaluated"]["evaluation"]
    assert ev["recommended_trial_id"] is not None
    best = next(r for r in ev["leaderboard"] if r["trial_id"] == ev["recommended_trial_id"])
    assert best["adapter"] == "logistic" and best["vs_baseline"]["ci_low"] > 0


def test_final_evaluation_is_recorded_once(completed):
    a, fe = completed["atlas"], completed["final"]["final_evaluation"]
    assert fe["holdout_rows"] > 0 and fe["holdout_positives"] > 0
    assert fe["selected"]["average_precision"]["value"] is not None
    lock = a.db.one("SELECT * FROM selection_locks WHERE run_id = ?", (completed["run_id"],))
    assert lock["final_evaluated_at"] and lock["protocol_hash"] == completed["lock"]["protocol_hash"]


def test_reproduction_matches_exactly(completed):
    rep = completed["repro"]
    assert rep["matched"], rep["checks"]
    assert all(m["abs_diff"] in (0.0, None) for m in rep["metric_differences"])
    assert completed["atlas"].run_snapshot(completed["repro_run"])["run"]["state"] == "completed"


def test_report_is_built_from_stored_numbers(completed):
    a = completed["atlas"]
    text = run_report(a, completed["run_id"])
    fe = completed["final"]["final_evaluation"]
    assert f"{fe['selected']['average_precision']['value']:.4f}" in text
    assert "Locked holdout evaluation" in text and "synthetic" in text


def test_events_are_ordered_and_complete(completed):
    a = completed["atlas"]
    pid = completed["final"]["run"]["project_id"]
    seqs = [
        r["sequence"]
        for r in a.db.all("SELECT sequence FROM events WHERE project_id = ? ORDER BY sequence", (pid,))
    ]
    assert seqs == list(range(1, len(seqs) + 1))
    kinds = {r["kind"] for r in a.db.all("SELECT kind FROM events WHERE run_id = ?", (completed["run_id"],))}
    assert {
        "plan.approved",
        "task.succeeded",
        "trial.completed",
        "evaluation.completed",
        "selection.locked",
        "finaltest.completed",
        "run.completed",
    } <= kinds


def test_worker_killed_mid_trial_recovers_without_duplicates(tmp_path, small_csv):
    settings = make_settings(tmp_path, lease_seconds=1.0)
    a = Atlas(settings, n_resamples=20)
    mv2 = prepared_mission(a, small_csv)
    run_id = a.start_run(mv2["id"], actor=ACTOR, approve_plan=True)["run"]["id"]
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT),
        "ATLAS_ENV": "test",
        "ATLAS_DB_PATH": str(settings.db_path),
        "ATLAS_ARTIFACT_ROOT": str(settings.artifact_root),
        "ATLAS_DATA_ROOT": str(settings.data_root),
        "ATLAS_LEASE_SECONDS": "1",
        "ATLAS_FAULT": "after_fit:trial_logistic_01",
        "ATLAS_LOG_LEVEL": "WARNING",
    }
    proc = subprocess.run(
        [sys.executable, "-m", "apps.worker.main", "--until-idle", "--run", run_id],
        cwd=ROOT,
        env=env,
        timeout=600,
    )
    assert proc.returncode == 137  # the process really died mid-trial
    victim = a.db.one("SELECT * FROM tasks WHERE run_id = ? AND name = 'trial_logistic_01'", (run_id,))
    assert victim["state"] == "running" and victim["attempt"] == 1
    time.sleep(1.2)
    Worker(a, "w-recovery").run_until_idle(run_id)
    snap = a.run_snapshot(run_id)
    assert {t["state"] for t in snap["tasks"]} == {"succeeded"}
    assert a.db.one("SELECT attempt FROM tasks WHERE id = ?", (victim["id"],))["attempt"] == 2
    per_task = a.db.all(
        "SELECT task_id, COUNT(*) AS n FROM trials WHERE run_id = ? GROUP BY task_id", (run_id,)
    )
    assert all(r["n"] == 1 for r in per_task) and len(per_task) == 5
    assert (
        a.db.one("SELECT COUNT(*) AS n FROM events WHERE run_id = ? AND kind = 'task.recovered'", (run_id,))[
            "n"
        ]
        == 1
    )
