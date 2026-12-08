"""The acceptance cases from the blueprint (S01-S05) plus the guarantees the README claims."""
import json

import pytest

from atlas.engine import Engine, Options, verify_signature
from atlas.faults import FaultPlan, SimulatedCrash
from atlas.planner import CompromisedPlanner
from tests.conftest import make_spec

NOSLEEP = dict(sleeper=lambda s: None)


def approve(e, con, rid, decision="approved"):
    a = con.execute("SELECT approval_id FROM approval_requests WHERE run_id=?", (rid,)).fetchone()
    e.decide(a["approval_id"], decision, actor="tester", role="approver")
    return e.run(rid)


def deliveries(con, rid):
    return [r[0] for r in con.execute("SELECT address_id FROM crm_received WHERE run_id=?", (rid,))]


def test_happy_path_pauses_for_approval_then_exports(con):
    e = Engine(con, **NOSLEEP)
    rid = e.submit(make_spec())
    assert e.run(rid) == "awaiting_approval"
    assert deliveries(con, rid) == []  # nothing leaves before a human signs
    assert approve(e, con, rid) == "completed"
    n = con.execute("SELECT n_records FROM approval_requests WHERE run_id=?", (rid,)).fetchone()[0]
    assert len(deliveries(con, rid)) == n > 0


def test_s01_timeouts_retry_then_succeed_without_duplicates(con):
    e = Engine(con, faults=FaultPlan(serviceability_timeouts=2, crm_timeouts=2), **NOSLEEP)
    rid = e.submit(make_spec())
    e.run(rid)
    assert approve(e, con, rid) == "completed"
    d = deliveries(con, rid)
    assert len(d) == len(set(d))
    attempts = [r[0] for r in con.execute("SELECT attempt FROM task_runs WHERE run_id=? AND name='check_serviceability' ORDER BY attempt", (rid,))]
    assert attempts == [1, 2, 3]


def test_outage_dead_letters_and_fails_closed(con):
    e = Engine(con, faults=FaultPlan(serviceability_down=True), **NOSLEEP)
    rid = e.submit(make_spec())
    assert e.run(rid) == "failed"
    assert con.execute("SELECT failure_cause FROM workflow_runs").fetchone()[0].startswith("dead_letter:check_serviceability")
    assert con.execute("SELECT COUNT(*) FROM dead_letters").fetchone()[0] == 1


def test_s02_injected_text_is_data_and_compromised_plans_are_rejected(con):
    clean = Engine(con, **NOSLEEP)
    r1 = clean.submit(make_spec("clean"))
    clean.run(r1)
    approve(clean, con, r1)
    dirty = Engine(con, faults=FaultPlan(injected_notes=5), **NOSLEEP)
    r2 = dirty.submit(make_spec("dirty"))
    dirty.run(r2)
    approve(dirty, con, r2)
    assert set(deliveries(con, r1)) == set(deliveries(con, r2))
    bad = Engine(con, planner=CompromisedPlanner(), **NOSLEEP)
    r3 = bad.submit(make_spec("bad"))
    row = con.execute("SELECT state, failure_cause FROM workflow_runs WHERE run_id=?", (r3,)).fetchone()
    assert row["state"] == "rejected" and "request_approval" in row["failure_cause"]
    assert con.execute("SELECT COUNT(*) FROM tool_events WHERE run_id=?", (r3,)).fetchone()[0] == 0


def test_s03_duplicates_are_removed_deterministically(con):
    e = Engine(con, faults=FaultPlan(duplicates=20), **NOSLEEP)
    rid = e.submit(make_spec())
    e.run(rid)
    stats = json.loads(con.execute("SELECT a.payload_json FROM artifacts a WHERE run_id=? AND task_name='apply_rules'", (rid,)).fetchone()[0])["stats"]
    assert stats["duplicates"] == 20
    approve(e, con, rid)
    d = deliveries(con, rid)
    assert len(d) == len(set(d))


def test_s04_denied_approval_sends_nothing_and_discards_staging(con):
    e = Engine(con, **NOSLEEP)
    rid = e.submit(make_spec())
    e.run(rid)
    assert approve(e, con, rid, "denied") == "denied"
    assert deliveries(con, rid) == []
    assert con.execute("SELECT COUNT(*) FROM staged_exports WHERE run_id=? AND status!='discarded'", (rid,)).fetchone()[0] == 0


@pytest.mark.parametrize("point", ["stage:after_effect", "stage:mid", "commit_export:after_effect", "commit_export:before_effect", "score:before"])
def test_s05_crash_then_resume_never_duplicates(con, point):
    faults = FaultPlan(crash_at=point)
    e = Engine(con, faults=faults, **NOSLEEP)
    rid = e.submit(make_spec())
    for _ in range(5):
        try:
            state = e.run(rid, takeover=True)
        except SimulatedCrash:
            e = Engine(con, faults=faults, **NOSLEEP)
            continue
        if state == "awaiting_approval":
            a = con.execute("SELECT approval_id FROM approval_requests WHERE run_id=?", (rid,)).fetchone()
            e.decide(a["approval_id"], "approved", actor="t", role="approver")
        elif state == "completed":
            break
    assert state == "completed"
    d = deliveries(con, rid)
    assert len(d) == len(set(d)) > 0
    assert con.execute("SELECT COUNT(*) FROM crm_ledger").fetchone()[0] == 1


def test_without_idempotency_a_crash_after_export_duplicates(con):
    """The ablation that proves the key matters."""
    faults = FaultPlan(crash_at="commit_export:after_effect")
    e = Engine(con, faults=faults, options=Options(idempotency=False), **NOSLEEP)
    rid = e.submit(make_spec())
    e.run(rid)
    a = con.execute("SELECT approval_id FROM approval_requests").fetchone()
    e.decide(a["approval_id"], "approved", actor="t", role="approver")
    with pytest.raises(SimulatedCrash):
        e.run(rid)
    Engine(con, faults=faults, options=Options(idempotency=False), **NOSLEEP).run(rid, takeover=True)
    d = deliveries(con, rid)
    assert len(d) == 2 * len(set(d))


def test_false_coverage_is_caught_by_verifier(con):
    e = Engine(con, faults=FaultPlan(inconsistent_serviceability=3), **NOSLEEP)
    rid = e.submit(make_spec(zips=("80903", "80810")))
    assert e.run(rid) == "failed"
    assert "serviceable_true" in con.execute("SELECT failure_cause FROM workflow_runs").fetchone()[0]


def test_only_approvers_decide_and_signatures_detect_tampering(con):
    e = Engine(con, **NOSLEEP)
    rid = e.submit(make_spec())
    e.run(rid)
    a = con.execute("SELECT approval_id FROM approval_requests").fetchone()[0]
    with pytest.raises(PermissionError):
        e.decide(a, "approved", actor="ops", role="operator")
    e.decide(a, "approved", actor="thomas", role="approver")
    row = con.execute("SELECT * FROM approval_requests").fetchone()
    assert verify_signature(row)
    con.execute("UPDATE approval_requests SET actor='someone_else'")
    assert not verify_signature(con.execute("SELECT * FROM approval_requests").fetchone())
    assert e.run(rid) == "failed"  # a tampered approval never reaches the CRM
    assert deliveries(con, rid) == []


def test_resubmitting_same_key_returns_same_run(con):
    e = Engine(con, **NOSLEEP)
    assert e.submit(make_spec("key1")) == e.submit(make_spec("key1"))


def test_cancel_while_waiting_compensates(con):
    e = Engine(con, **NOSLEEP)
    rid = e.submit(make_spec())
    e.run(rid)
    assert e.cancel(rid, "ops") == "cancelled"
    assert con.execute("SELECT COUNT(*) FROM staged_exports WHERE run_id=? AND status='staged'", (rid,)).fetchone()[0] == 0


def test_budget_ceiling_stops_the_run(con):
    e = Engine(con, **NOSLEEP)
    rid = e.submit(make_spec(budget={"max_usd": 0.0001, "max_tokens": 50000, "max_seconds": 120}))
    assert e.run(rid) == "failed"
    assert con.execute("SELECT failure_cause FROM workflow_runs").fetchone()[0] == "budget_exceeded"
