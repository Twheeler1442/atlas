"""Release checks from the 16 Dec 2026 product review: trust in what the screen says, and an evaluation the
final-test rows cannot influence before they are opened."""

import numpy as np
import pytest

from atlas.contracts import Disposition
from atlas.data_engine.explore import column_summaries, rows
from atlas.data_engine.splits import HOLDOUT, TRAIN, VALIDATION, role_array
from atlas.experiment_engine.worker import Worker
from atlas.service import Atlas, CommandRejected
from tests.conftest import ACTOR, TEMPLATE, make_settings


def _ready_version(a: Atlas, csv: bytes, **changes) -> str:
    """Register, decide the findings the way a reviewer would, apply, and return the version ready to train."""
    pid = a.ensure_project("review")
    dv = a.ingest(pid, "practice.csv", csv)
    mv = a.create_mission_version(
        pid, {**TEMPLATE, "dataset_version_id": dv["id"], **changes}, created_by=ACTOR, reason="t"
    )
    a.investigate(mv["id"])
    for f in a.findings(mv["id"]):
        if f["status"] != "open":
            continue
        if f["proposed_action"]["kind"] in ("exclude_feature", "deduplicate_rows", "change_split_strategy"):
            a.disposition(
                f["finding_id"], Disposition(status="accepted", actor=ACTOR, rationale="apply the fix")
            )
        elif f["severity"] in ("high", "critical"):
            a.disposition(
                f["finding_id"], Disposition(status="justified", actor=ACTOR, rationale="known in time")
            )
    new = a.apply_accepted_findings(mv["id"], actor=ACTOR)
    return new["id"] if new else mv["id"]


def _train(a: Atlas, mv: str) -> str:
    run = a.start_run(mv, actor=ACTOR, approve_plan=True)["run"]["id"]
    Worker(a, worker_id="t").run_until_idle(run)
    return run


@pytest.fixture
def a(tmp_path):
    return Atlas(make_settings(tmp_path), n_resamples=40)


def test_flipping_final_test_labels_changes_no_advice_or_chart(a, small_data):
    df = small_data[0].copy()
    from atlas.contracts import MissionContract
    from atlas.data_engine.profile import profile_frame
    from atlas.model_advice import advise

    c = MissionContract.model_validate({**TEMPLATE, "dataset_version_id": "dsv_x"})
    roles = role_array(df, c)
    flipped = df.copy()
    flipped.loc[roles == HOLDOUT, "churn_30d"] = 1 - flipped.loc[roles == HOLDOUT, "churn_30d"]
    assert (flipped["churn_30d"] != df["churn_30d"]).sum() > 0
    assert (role_array(flipped, c) == roles).all()  # a temporal split never reads labels
    train = roles == TRAIN
    prof = profile_frame(
        df, target=c.target, entity_key=c.entity_key, prediction_timestamp=c.prediction_timestamp
    )
    assert advise(df, prof, c, train_mask=train) == advise(flipped, prof, c, train_mask=train)
    assert column_summaries(df, c, train_mask=train) == column_summaries(flipped, c, train_mask=train)
    # and without the mask the flip would have shown, so the test can tell the difference
    assert column_summaries(df, c) != column_summaries(flipped, c)


def test_pending_change_blocks_training_until_applied(a, small_csv):
    pid = a.ensure_project("pending")
    dv = a.ingest(pid, "practice.csv", small_csv)
    mv = a.create_mission_version(
        pid, {**TEMPLATE, "dataset_version_id": dv["id"]}, created_by=ACTOR, reason="t"
    )
    a.investigate(mv["id"])
    leak = next(f for f in a.findings(mv["id"]) if f["check"] == "post_outcome_feature")
    a.disposition(
        leak["finding_id"], Disposition(status="accepted", actor=ACTOR, rationale="after the outcome")
    )
    r = a.readiness(mv["id"])
    assert not r["ready_to_train"]
    assert any("termination_date" in p["change"] for p in r["pending_changes"])
    assert any("still a feature" in x for x in r["reasons"])
    new = a.apply_accepted_findings(mv["id"], actor=ACTOR)
    # apply checks the new version straight away; nobody has to remember to investigate it
    assert a.db.one("SELECT 1 FROM profiles WHERE mission_version_id = ?", (new["id"],))
    assert not any("termination_date" in p["change"] for p in a.readiness(new["id"])["pending_changes"])


def test_shuffled_labels_default_to_no_selection(a, small_data):
    df = small_data[0].copy()
    df["churn_30d"] = np.random.default_rng(1).permutation(df["churn_30d"].to_numpy())
    mv = _ready_version(a, df.to_csv(index=False).encode())
    run = _train(a, mv)
    ev = a.evaluation(run)
    assert ev["recommended_trial_id"] is None
    assert ev["model_choice"]["summary"].startswith("No model beat the baseline")
    assert "did not beat the baseline" in ev["model_choice"]["types"][0]["verdict"]
    with pytest.raises(CommandRejected, match="no candidate"):
        a.lock_selection(run, actor=ACTOR)
    best = ev["leaderboard"][0]["trial_id"]
    if best == ev["baseline_trial_id"]:
        best = ev["leaderboard"][1]["trial_id"]
    with pytest.raises(CommandRejected, match="rationale"):
        a.lock_selection(run, actor=ACTOR, trial_id=best, rationale="ok")
    lock = a.lock_selection(run, actor=ACTOR, trial_id=best, rationale="testing an override path on purpose")
    dec = a.db.one(
        "SELECT scope_json, rationale FROM decisions WHERE action = 'selection.lock' AND run_id = ?", (run,)
    )
    assert '"override":true' in dec["scope_json"] and "on purpose" in dec["rationale"]
    assert lock


def test_one_date_file_fails_early_with_a_repair_message(a, small_data):
    df = small_data[0].copy()
    df["snapshot_date"] = "2025-01-31"
    pid = a.ensure_project("one-date")
    dv = a.ingest(pid, "one_date.csv", df.to_csv(index=False).encode())
    mv = a.create_mission_version(
        pid, {**TEMPLATE, "dataset_version_id": dv["id"]}, created_by=ACTOR, reason="t"
    )
    a.investigate(mv["id"])
    f = next(x for x in a.findings(mv["id"]) if x["check"] == "split_infeasible")
    assert f["severity"] == "critical" and "more distinct dates" in f["summary"]
    assert f["explanation"]["blocks_training"]
    assert not a.readiness(mv["id"])["ready_to_train"]
    prev = a.split_preview(mv["id"])
    assert prev["ok"] is False and "group" in prev["repair"]


def test_split_preview_lists_windows_and_gaps(a, small_csv):
    mv = _ready_version(a, small_csv)
    p = a.split_preview(mv)
    assert p["ok"] and set(p["roles"]) == {"train", "validation", "holdout"}
    assert p["roles"]["train"]["last_date"] < p["roles"]["validation"]["first_date"]
    assert len(p["folds"]) == 3 and all(f["gap_days"] is not None for f in p["folds"])


def test_one_active_run_per_version_and_reproductions_are_labelled(a, small_csv):
    mv = _ready_version(a, small_csv)
    first = a.start_run(mv, actor=ACTOR, approve_plan=True)["run"]["id"]
    with pytest.raises(CommandRejected, match="still"):
        a.start_run(mv, actor=ACTOR, approve_plan=True)
    Worker(a, worker_id="t").run_until_idle(first)
    trial = a.evaluation(first)["recommended_trial_id"]
    rep = a.reproduce(trial, actor=ACTOR)
    Worker(a, worker_id="t").run_until_idle(rep)
    runs = {r["id"]: r for r in a.project(a.mission_version(mv)["project_id"])["runs"]}
    assert runs[rep]["kind"] == "reproduction" and runs[rep]["reproduces_run_id"] == first
    assert runs[first]["kind"] == "analysis"


def test_outcomes_stay_sealed_until_used_and_reuse_is_recorded(a, small_csv):
    mv = _ready_version(a, small_csv)
    c = a.contract(mv)
    df = a.load_frame(c.dataset_version_id)
    roles = a.split_roles(mv)
    view = rows(
        df, limit=200, roles=roles, masked_roles=a.sealed_roles(mv), target=c.target, role="final test"
    )
    col = view["columns"].index(c.target)
    assert view["total"] == int((roles == HOLDOUT).sum())
    assert {r[col] for r in view["rows"]} == {"(sealed)"}
    # a search for an outcome value cannot pick out sealed rows
    hits = rows(df, q="1", column=c.target, roles=roles, masked_roles=a.sealed_roles(mv), target=c.target)
    assert all(roles[i] == TRAIN for i in hits["row_numbers"])

    run = _train(a, mv)
    assert VALIDATION not in a.sealed_roles(mv) and HOLDOUT in a.sealed_roles(mv)
    a.lock_selection(run, actor=ACTOR)
    Worker(a, worker_id="t").run_until_idle(run)
    assert a.sealed_roles(mv) == ()
    assert a.run_snapshot(run)["holdout_prior_uses"] == []

    second = _train(a, mv)
    assert a.run_snapshot(second)["holdout_prior_uses"] == [run]
