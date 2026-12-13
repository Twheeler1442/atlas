"""Run and task state machines. Every state change is a compare-and-set against the stored state."""

from __future__ import annotations

import sqlite3

from atlas.contracts import RunState, TaskState
from atlas.metadata import utcnow

R = RunState
T = TaskState

RUN_TRANSITIONS: dict[RunState, frozenset[RunState]] = {
    R.DRAFT: frozenset({R.INVESTIGATING, R.BLOCKED, R.CANCELED}),
    R.INVESTIGATING: frozenset({R.REVIEW, R.BLOCKED, R.CANCELED, R.FAILED}),
    R.REVIEW: frozenset({R.INVESTIGATING, R.RUNNING, R.BLOCKED, R.CANCELED}),
    R.RUNNING: frozenset({R.EVALUATING, R.BLOCKED, R.CANCELED, R.FAILED}),
    R.EVALUATING: frozenset({R.REVIEW, R.FINAL_TEST, R.COMPLETED, R.CANCELED, R.FAILED}),
    R.FINAL_TEST: frozenset({R.REGISTRY, R.COMPLETED, R.CANCELED, R.FAILED}),
    R.REGISTRY: frozenset({R.LOCAL_DEPLOYMENT, R.COMPLETED, R.CANCELED}),
    R.LOCAL_DEPLOYMENT: frozenset({R.MONITORING, R.CANCELED, R.FAILED}),
    R.MONITORING: frozenset({R.REVIEW, R.COMPLETED, R.CANCELED}),
    R.BLOCKED: frozenset({R.INVESTIGATING, R.REVIEW, R.CANCELED}),
    R.COMPLETED: frozenset(),
    R.CANCELED: frozenset(),
    R.FAILED: frozenset(),
}

TERMINAL_RUN_STATES = frozenset(s for s, nxt in RUN_TRANSITIONS.items() if not nxt)

TASK_TRANSITIONS: dict[TaskState, frozenset[TaskState]] = {
    T.DRAFT: frozenset({T.QUEUED, T.SKIPPED, T.CANCELED}),
    T.QUEUED: frozenset({T.LEASED, T.SKIPPED, T.CANCELED, T.SUPERSEDED, T.BLOCKED}),
    T.LEASED: frozenset({T.RUNNING, T.QUEUED, T.FAILED, T.CANCELED}),
    T.RUNNING: frozenset({T.SUCCEEDED, T.FAILED, T.QUEUED, T.CANCELED, T.PRUNED}),
    T.WAITING_APPROVAL: frozenset({T.QUEUED, T.CANCELED}),
    T.BLOCKED: frozenset({T.QUEUED, T.CANCELED, T.SKIPPED}),
    T.SUCCEEDED: frozenset(),
    T.FAILED: frozenset(),
    T.PRUNED: frozenset(),
    T.CANCELED: frozenset(),
    T.SKIPPED: frozenset(),
    T.SUPERSEDED: frozenset(),
}

TERMINAL_TASK_STATES = frozenset(s for s, nxt in TASK_TRANSITIONS.items() if not nxt)


class IllegalTransition(ValueError):
    pass


class StaleState(RuntimeError):
    """The stored state was not what the caller expected: someone else moved it first."""


def check_run_transition(src: RunState, dst: RunState) -> None:
    if dst not in RUN_TRANSITIONS[RunState(src)]:
        raise IllegalTransition(f"run {src} -> {dst} is not allowed")


def check_task_transition(src: TaskState, dst: TaskState) -> None:
    if dst not in TASK_TRANSITIONS[TaskState(src)]:
        raise IllegalTransition(f"task {src} -> {dst} is not allowed")


def cas_run(conn: sqlite3.Connection, run_id: str, expected: RunState, new: RunState, **fields) -> None:
    check_run_transition(expected, new)
    sets = ["state = ?"]
    params: list = [new.value]
    for k, v in fields.items():
        sets.append(f"{k} = ?")
        params.append(v)
    if new in TERMINAL_RUN_STATES:
        sets.append("finished_at = ?")
        params.append(utcnow())
    if new == RunState.RUNNING:
        sets.append("started_at = COALESCE(started_at, ?)")
        params.append(utcnow())
    cur = conn.execute(
        f"UPDATE runs SET {', '.join(sets)} WHERE id = ? AND state = ?", (*params, run_id, expected.value)
    )
    if cur.rowcount != 1:
        raise StaleState(f"run {run_id} was not in state {expected}")


def cas_task(
    conn: sqlite3.Connection,
    task_id: str,
    expected: TaskState,
    new: TaskState,
    *,
    owner: str | None = None,
    **fields,
) -> None:
    check_task_transition(expected, new)
    sets = ["state = ?", "updated_at = ?"]
    params: list = [new.value, utcnow()]
    for k, v in fields.items():
        sets.append(f"{k} = ?")
        params.append(v)
    where = "id = ? AND state = ?"
    wparams: list = [task_id, expected.value]
    if owner is not None:
        where += " AND lease_owner = ?"
        wparams.append(owner)
    cur = conn.execute(f"UPDATE tasks SET {', '.join(sets)} WHERE {where}", (*params, *wparams))
    if cur.rowcount != 1:
        raise StaleState(f"task {task_id} was not in state {expected}" + (f" under {owner}" if owner else ""))
