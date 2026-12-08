"""Command line: init, demo, worker, serve.

  python -m atlas.cli init                 create the database, seed synthetic data, train the model
  python -m atlas.cli demo                 the flagship demo: fault, crash, recovery, deny, approve, audit
  python -m atlas.cli worker RUN_ID [--faults JSON] [--takeover]
  python -m atlas.cli serve                API + dashboard on :8000
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

from . import data, db, model
from .engine import Engine
from .faults import FaultPlan
from .spec import WorkflowSpec

ALL_TOOLS = ["sql_read", "serviceability_api", "rules_engine", "propensity_score", "verifier", "stage_export", "request_approval", "commit_export"]


def demo_spec(key: str, zips: list[str]) -> WorkflowSpec:
    return WorkflowSpec(workflow_id=key, goal="Stage eligible new serviceable addresses for the weekly mailer campaign",
                        target_zips=zips, as_of="2026-12-07", allowed_tools=ALL_TOOLS, idempotency_key=key)


def cmd_init(_):
    con = db.connect()
    db.init(con)
    data.seed_business_data(con)
    m = model.train()
    model.save(m)
    print(f"database {db.db_path()} seeded; model {m.version}")
    print(json.dumps(m.metrics, indent=2))


def cmd_worker(a):
    con = db.connect()
    faults = FaultPlan(**json.loads(a.faults)) if a.faults else FaultPlan()
    print(Engine(con, faults=faults, sleeper=lambda s: None).run(a.run_id, takeover=a.takeover))


def cmd_demo(_):
    con = db.connect()
    db.init(con)
    if not con.execute("SELECT COUNT(*) FROM candidate_addresses").fetchone()[0]:
        data.seed_business_data(con)
    say = lambda s: print(f"\n== {s}")
    # Run 1: the serviceability API fails twice, then the worker process is killed after staging.
    s1 = demo_spec(f"demo_w50_{db.new_id('k')}", ["80903", "80904", "80905", "80906"])
    rid = Engine(con).submit(s1, actor="ops")
    say(f"run 1 {rid}: serviceability API times out twice; worker process is killed right after staging")
    faults = {"serviceability_timeouts": 2, "crash_at": "stage:after_effect", "hard_process_crash": True}
    p = subprocess.run([sys.executable, "-m", "atlas.cli", "worker", rid, "--faults", json.dumps(faults)], capture_output=True, text=True)
    print(f"worker exit code {p.returncode} (137 = killed)")
    say("a fresh worker resumes from the checkpoint")
    print("state:", Engine(con, sleeper=lambda s: None).run(rid, takeover=True))
    print("tasks:", [(r["name"], r["status"], r["attempt"], r["error_code"]) for r in con.execute("SELECT * FROM task_runs WHERE run_id=? ORDER BY started_at", (rid,))])
    staged = con.execute("SELECT COUNT(*), COUNT(DISTINCT address_id) FROM staged_exports WHERE run_id=?", (rid,)).fetchone()
    print(f"staged rows {staged[0]}, distinct {staged[1]} (no duplicates after the crash)")
    a1 = con.execute("SELECT * FROM approval_requests WHERE run_id=?", (rid,)).fetchone()
    # Run 2: different ZIPs, will be denied.
    s2 = demo_spec(f"demo_w50b_{db.new_id('k')}", ["80907", "80908"])
    r2 = Engine(con).submit(s2, actor="ops")
    Engine(con, sleeper=lambda s: None).run(r2)
    a2 = con.execute("SELECT * FROM approval_requests WHERE run_id=?", (r2,)).fetchone()
    say(f"review: run 1 proposes {a1['n_records']} addresses, run 2 proposes {a2['n_records']}")
    e = Engine(con, sleeper=lambda s: None)
    e.decide(a2["approval_id"], "denied", actor="thomas", role="approver", reason="ZIP 80908 already mailed this month")
    print("run 2:", e.run(r2))
    e.decide(a1["approval_id"], "approved", actor="thomas", role="approver")
    print("run 1:", e.run(rid))
    say("audit trail for run 1")
    for r in con.execute("SELECT actor, action, detail FROM audit_log WHERE run_id=? ORDER BY seq", (rid,)):
        print(f"  {r['actor']:<18} {r['action']:<28} {(r['detail'] or '')[:90]}")
    print("\nCRM deliveries for run 1:", con.execute("SELECT COUNT(*) FROM crm_received WHERE run_id=?", (rid,)).fetchone()[0],
          "| for run 2:", con.execute("SELECT COUNT(*) FROM crm_received WHERE run_id=?", (r2,)).fetchone()[0])


def cmd_serve(a):
    import uvicorn
    uvicorn.run("atlas.api:app", host=a.host, port=a.port)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="atlas")
    sub = ap.add_subparsers(required=True)
    sub.add_parser("init").set_defaults(fn=cmd_init)
    sub.add_parser("demo").set_defaults(fn=cmd_demo)
    w = sub.add_parser("worker")
    w.add_argument("run_id")
    w.add_argument("--faults")
    w.add_argument("--takeover", action="store_true")
    w.set_defaults(fn=cmd_worker)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
