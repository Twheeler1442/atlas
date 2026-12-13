"""Scientific regression and policy invariants on synthetic data with known planted traps."""

import time

import pytest

from atlas.contracts import Disposition, TaskState
from atlas.evaluation.holdout import HoldoutAccessDenied, open_holdout
from atlas.experiment_engine.worker import Worker
from atlas.service import CommandRejected
from tests.conftest import ACTOR, ingest_and_mission, prepared_mission

# ------------------------------------------------------------------ leakage radar


@pytest.fixture
def investigated(atlas, small_csv):
    _, dv, mv = ingest_and_mission(atlas, small_csv)
    out = atlas.investigate(mv["id"])
    return mv, {(f["check"], tuple(f["affected_columns"])): f for f in out["findings"]}


def test_radar_finds_every_planted_trap(investigated, small_data):
    _, found = investigated
    _, manifest = small_data
    traps = manifest["planted_traps"]
    post = found[("post_outcome_feature", ("termination_date",))]
    assert post["severity"] == "critical" and post["scope"] == "pre_holdout"
    proxy = found[("target_proxy", ("save_desk_contact_30d",))]
    assert proxy["severity"] == "high" and proxy["evidence"]["strength"] >= 0.9
    assert ("identifier_as_feature", ("record_id",)) in found
    dups = found[("exact_duplicate_rows", ())]
    assert dups["evidence"]["count"] == traps["exact_duplicates"]["count"]
    ts = found[("timestamp_after_prediction_time", ("last_payment_date",))]
    assert ts["evidence"]["rows_after"] >= traps["future_timestamps"]["count"]


def test_radar_does_not_flag_legitimate_features(investigated):
    _, found = investigated
    proxies = {cols[0] for (check, cols) in found if check == "target_proxy"}
    assert proxies == {"save_desk_contact_30d"}
    assert not any(check == "post_outcome_feature" and cols != ("termination_date",) for check, cols in found)


def test_label_screen_never_reads_holdout_rows(investigated, small_data):
    _, found = investigated
    df, _ = small_data
    proxy = found[("target_proxy", ("save_desk_contact_30d",))]
    assert proxy["evidence"]["screen_rows"] < 0.85 * len(df)


def test_random_split_on_repeated_entities_is_flagged(atlas, small_csv):
    _, _, mv = ingest_and_mission(atlas, small_csv, validation={"strategy": "stratified_random", "seed": 1})
    checks = {f["check"]: f for f in atlas.investigate(mv["id"])["findings"]}
    assert checks["repeated_entities_random_split"]["severity"] == "high"


# ------------------------------------------------------------------ gates


def test_open_critical_finding_blocks_the_run(atlas, investigated):
    mv, _ = investigated
    snap = atlas.start_run(mv["id"], actor=ACTOR, approve_plan=True)
    assert snap["run"]["state"] == "blocked"
    assert any("termination_date" in r for r in snap["blocked_reasons"])
    assert snap["tasks"] == []  # nothing was scheduled


def test_accepted_but_unapplied_finding_still_blocks(atlas, investigated):
    mv, found = investigated
    for key in [
        ("post_outcome_feature", ("termination_date",)),
        ("target_proxy", ("save_desk_contact_30d",)),
    ]:
        atlas.disposition(
            found[key]["finding_id"], Disposition(status="accepted", actor=ACTOR, rationale="exclude it")
        )
    snap = atlas.start_run(mv["id"], actor=ACTOR, approve_plan=True)
    assert snap["run"]["state"] == "blocked"
    assert any("still a feature" in r for r in snap["blocked_reasons"])


def test_disposition_is_final_once_made(atlas, investigated):
    _, found = investigated
    fid = found[("post_outcome_feature", ("termination_date",))]["finding_id"]
    atlas.disposition(fid, Disposition(status="accepted", actor=ACTOR, rationale="exclude it"))
    with pytest.raises(CommandRejected):
        atlas.disposition(fid, Disposition(status="dismissed", actor=ACTOR, rationale="changed my mind"))


def test_observer_mode_never_executes(atlas, small_csv):
    mv2 = prepared_mission(atlas, small_csv, autonomy_mode="observer")
    snap = atlas.start_run(mv2["id"], actor=ACTOR, approve_plan=True)
    assert snap["run"]["state"] == "blocked"
    assert any("observer" in r for r in snap["blocked_reasons"])


def test_copilot_waits_for_plan_approval(atlas, small_csv):
    mv2 = prepared_mission(atlas, small_csv)
    snap = atlas.start_run(mv2["id"], actor=ACTOR)
    assert snap["run"]["state"] == "review" and snap["tasks"] == []
    atlas.approve_plan(snap["run"]["id"], actor=ACTOR)
    assert atlas.run_snapshot(snap["run"]["id"])["run"]["state"] == "running"
    with pytest.raises(CommandRejected):
        atlas.approve_plan(snap["run"]["id"], actor=ACTOR)


def test_idempotent_run_submission(atlas, small_csv):
    mv2 = prepared_mission(atlas, small_csv)
    a = atlas.start_run(mv2["id"], actor=ACTOR, idempotency_key="k1")
    b = atlas.start_run(mv2["id"], actor=ACTOR, idempotency_key="k1")
    assert a["run"]["id"] == b["run"]["id"]


# ------------------------------------------------------------------ holdout protection


def test_holdout_is_sealed_until_lock_and_opens_once(completed):
    a, run_id = completed["atlas"], completed["run_id"]
    with pytest.raises(HoldoutAccessDenied, match="already evaluated"):
        open_holdout(a.db, a.store, run_id=run_id, requester_kind="final_test", actor="user:again")
    with pytest.raises(HoldoutAccessDenied, match="may not read"):
        open_holdout(a.db, a.store, run_id=run_id, requester_kind="trial", actor="user:peek")
    denials = a.db.all("SELECT * FROM decisions WHERE run_id = ? AND action = 'open_holdout'", (run_id,))
    assert len(denials) >= 2 and all(d["policy_outcome"] == "denied" for d in denials)
    assert (
        a.db.one("SELECT COUNT(*) AS n FROM events WHERE run_id = ? AND kind = 'access.denied'", (run_id,))[
            "n"
        ]
        >= 2
    )


def test_no_holdout_metric_exists_before_the_lock(completed):
    a = completed["atlas"]
    ev_seq = a.db.one(
        "SELECT sequence FROM events WHERE run_id = ? AND kind = 'evaluation.completed'",
        (completed["run_id"],),
    )["sequence"]
    lock_seq = a.db.one(
        "SELECT sequence FROM events WHERE run_id = ? AND kind = 'selection.locked'", (completed["run_id"],)
    )["sequence"]
    final_seq = a.db.one(
        "SELECT sequence FROM events WHERE run_id = ? AND kind = 'finaltest.completed'",
        (completed["run_id"],),
    )["sequence"]
    assert ev_seq < lock_seq < final_seq
    holdout_metrics = a.db.all(
        """SELECT m.* FROM metrics m JOIN trials t ON t.id = m.trial_id WHERE t.run_id = ? AND m.scope = 'holdout'""",
        (completed["run_id"],),
    )
    assert holdout_metrics and all(
        a.db.one("SELECT trial_key FROM trials WHERE id = ?", (m["trial_id"],))["trial_key"].startswith(
            "final:"
        )
        for m in holdout_metrics
    )


def test_lock_rules(atlas, small_csv):
    mv2 = prepared_mission(atlas, small_csv)
    snap = atlas.start_run(mv2["id"], actor=ACTOR, approve_plan=True)
    run_id = snap["run"]["id"]
    with pytest.raises(CommandRejected, match="only after evaluation"):
        atlas.lock_selection(run_id, actor=ACTOR)
    Worker(atlas, "w").run_until_idle(run_id)
    ev = atlas.evaluation(run_id)
    with pytest.raises(CommandRejected, match="not an eligible candidate"):
        atlas.lock_selection(
            run_id, actor=ACTOR, trial_id=ev["baseline_trial_id"], rationale="baseline is simpler, ship it"
        )
    other = next(
        r["trial_id"]
        for r in ev["leaderboard"]
        if r["trial_id"] not in (ev["recommended_trial_id"], ev["baseline_trial_id"])
    )
    with pytest.raises(CommandRejected, match="rationale"):
        atlas.lock_selection(run_id, actor=ACTOR, trial_id=other)
    atlas.lock_selection(run_id, actor=ACTOR)
    with pytest.raises(CommandRejected):
        atlas.lock_selection(run_id, actor=ACTOR)


# ------------------------------------------------------------------ execution invariants


def test_lost_lease_commits_nothing(atlas, small_csv):
    mv2 = prepared_mission(atlas, small_csv)
    run_id = atlas.start_run(mv2["id"], actor=ACTOR, approve_plan=True)["run"]["id"]
    w = Worker(atlas, "w-split")
    assert w.run_once(run_id)  # split
    task = atlas.queue.lease("w-slow", run_id=run_id)
    atlas.queue.start(task, "w-slow")
    atlas.queue.recover_expired(now=time.time() + 10_000)  # the slow worker's lease expires
    from atlas.experiment_engine.handlers import handle_trial

    with pytest.raises(Exception, match="not in state running"):
        handle_trial(atlas, task, "w-slow")
    assert atlas.db.one("SELECT COUNT(*) AS n FROM trials WHERE task_id = ?", (task["id"],))["n"] == 0
    Worker(atlas, "w-2").run_until_idle(run_id)
    assert atlas.db.one("SELECT COUNT(*) AS n FROM trials WHERE task_id = ?", (task["id"],))["n"] == 1
    t = atlas.db.one("SELECT * FROM tasks WHERE id = ?", (task["id"],))
    assert t["state"] == TaskState.SUCCEEDED and t["attempt"] == 2


def test_cancel_stops_scheduling_and_is_idempotent(atlas, small_csv):
    mv2 = prepared_mission(atlas, small_csv)
    run_id = atlas.start_run(mv2["id"], actor=ACTOR, approve_plan=True)["run"]["id"]
    w = Worker(atlas, "w")
    w.run_once(run_id)
    snap = atlas.cancel_run(run_id, actor=ACTOR)
    assert snap["run"]["state"] == "canceled"
    assert {t["state"] for t in snap["tasks"] if t["name"] != "split"} == {"canceled"}
    assert atlas.queue.cancel_run(run_id) is False
    assert w.run_once(run_id) is False
    assert atlas.db.one("SELECT COUNT(*) AS n FROM trials WHERE run_id = ?", (run_id,))["n"] == 0


def test_exhausted_wall_clock_budget_stops_new_trials(atlas, small_csv):
    mv2 = prepared_mission(atlas, small_csv)
    run_id = atlas.start_run(mv2["id"], actor=ACTOR, approve_plan=True)["run"]["id"]
    w = Worker(atlas, "w")
    w.run_once(run_id)  # split
    w.run_once(run_id)  # baseline
    with atlas.db.tx() as conn:
        conn.execute("UPDATE runs SET started_at = '2000-01-01T00:00:00+00:00' WHERE id = ?", (run_id,))
    w.run_until_idle(run_id)
    snap = atlas.run_snapshot(run_id)
    states = {t["name"]: t["state"] for t in snap["tasks"]}
    assert states["trial_prior_baseline_00"] == "succeeded"
    assert all(states[n] == "canceled" for n in states if n.startswith("trial_logistic"))
    assert states["evaluate"] == "succeeded"  # completed evidence is still evaluated and reported
    assert snap["evaluation"]["recommended_trial_id"] is None
    assert any("no eligible candidate" in r for r in snap["evaluation"]["reasons"])
