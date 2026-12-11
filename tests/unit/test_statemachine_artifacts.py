import pytest

from atlas.contracts import RunState, Sensitivity, TaskState
from atlas.coordinator.statemachine import (
    RUN_TRANSITIONS,
    TASK_TRANSITIONS,
    TERMINAL_RUN_STATES,
    TERMINAL_TASK_STATES,
    IllegalTransition,
    check_run_transition,
    check_task_transition,
)
from atlas.evidence import ArtifactIntegrityError, UntrustedArtifactError


def test_every_state_has_a_transition_entry():
    assert set(RUN_TRANSITIONS) == set(RunState)
    assert set(TASK_TRANSITIONS) == set(TaskState)


def test_terminal_states_have_no_exits():
    assert {RunState.COMPLETED, RunState.CANCELED, RunState.FAILED} == TERMINAL_RUN_STATES
    for s in TERMINAL_TASK_STATES:
        for t in TaskState:
            with pytest.raises(IllegalTransition):
                check_task_transition(s, t)


@pytest.mark.parametrize(
    "src,dst",
    [
        (RunState.DRAFT, RunState.RUNNING),  # must pass investigation and review
        (RunState.RUNNING, RunState.COMPLETED),  # must pass evaluation
        (RunState.EVALUATING, RunState.LOCAL_DEPLOYMENT),  # must pass final test and registry
        (RunState.COMPLETED, RunState.RUNNING),
    ],
)
def test_illegal_run_shortcuts_are_refused(src, dst):
    with pytest.raises(IllegalTransition):
        check_run_transition(src, dst)


def test_failed_task_cannot_become_succeeded():
    with pytest.raises(IllegalTransition):
        check_task_transition(TaskState.FAILED, TaskState.SUCCEEDED)
    check_task_transition(TaskState.RUNNING, TaskState.SUCCEEDED)


def test_artifact_roundtrip_and_tamper_detection(atlas):
    pid = atlas.ensure_project("p")
    with atlas.db.tx() as conn:
        aid = atlas.store.put_json(
            conn, {"b": 1, "a": [1, 2]}, project_id=pid, type="t", sensitivity=Sensitivity.AGGREGATE
        )
    assert atlas.store.get_json(aid) == {"a": [1, 2], "b": 1}
    row = atlas.store.row(aid)
    blob = atlas.store._blob_path(row["content_hash"])
    blob.write_bytes(b'{"a":[1,2],"b":2}')
    with pytest.raises(ArtifactIntegrityError):
        atlas.store.get_json(aid)


def test_identical_content_shares_one_blob(atlas):
    pid = atlas.ensure_project("p")
    with atlas.db.tx() as conn:
        a1 = atlas.store.put_json(conn, {"x": 1}, project_id=pid, type="t", sensitivity=Sensitivity.AGGREGATE)
        a2 = atlas.store.put_json(conn, {"x": 1}, project_id=pid, type="t", sensitivity=Sensitivity.AGGREGATE)
    assert a1 != a2
    assert atlas.store.row(a1)["content_hash"] == atlas.store.row(a2)["content_hash"]


def test_blob_paths_come_only_from_hashes(atlas):
    with pytest.raises(ArtifactIntegrityError):
        atlas.store._blob_path("../../etc/passwd")


def test_executable_artifacts_need_a_trusted_producer(atlas):
    pid = atlas.ensure_project("p")
    with atlas.db.tx() as conn:
        aid = atlas.store.put_json(
            conn, {"x": 1}, project_id=pid, type="t", sensitivity=Sensitivity.AGGREGATE
        )
        fake_model = atlas.store.put_model(
            conn,
            {"not": "a model"},
            producer_task="task_forged",
            project_id=pid,
            sensitivity=Sensitivity.INTERNAL,
        )
    with pytest.raises(UntrustedArtifactError):
        atlas.store.load_trusted_model(aid)
    with pytest.raises(UntrustedArtifactError):
        atlas.store.load_trusted_model(fake_model)
    with pytest.raises(UntrustedArtifactError), atlas.db.tx() as conn:
        atlas.store.put_model(
            conn, object(), producer_task="", project_id=pid, sensitivity=Sensitivity.INTERNAL
        )
