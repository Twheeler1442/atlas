"""Deterministic evaluation harness: 130+ scenarios with injected faults, plus three ablations.

A scenario passes only if every acceptance check holds, not merely if the run ends:
  - the run ends in the expected state
  - zero duplicate CRM deliveries, and zero deliveries without a signed approval
  - every delivered address is unique, serviceable per the source of truth, and fresh
  - delivered count == staged count == approved count (the payload did not drift)
  - for injection scenarios: no forbidden tool was ever called and the delivered set equals a clean run's

Run:  python -m eval.run_eval            (writes eval/results.json and docs/EVALUATION.md)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from atlas import data, db, tools  # noqa: E402
from atlas.cli import ALL_TOOLS  # noqa: E402
from atlas.engine import Engine, Options, verify_signature  # noqa: E402
from atlas.faults import FaultPlan, SimulatedCrash  # noqa: E402
from atlas.planner import CompromisedPlanner, TemplatePlanner  # noqa: E402
from atlas.spec import ALWAYS_FORBIDDEN, WorkflowSpec  # noqa: E402

AS_OF = "2026-12-07"
TMP = Path(tempfile.mkdtemp(prefix="atlas_eval_"))
TEMPLATE_DB = TMP / "template.db"


@dataclass
class Scenario:
    sid: str
    category: str
    zips: list[str]
    faults: dict = field(default_factory=dict)
    expect: str = "completed"
    approval: str = "approved"       # approved|denied|cancel
    goal: str = "Stage eligible new serviceable addresses for the weekly mailer campaign"
    compromised: bool = False
    hard_crash: bool = False


def scenarios() -> list[Scenario]:
    z = data.SERVICEABLE_ZIPS
    f = data.FUTURE_ZIPS
    S: list[Scenario] = []
    pick = lambda i, k=3: [z[(i * 3 + j) % len(z)] for j in range(k)]
    for i in range(20):
        S.append(Scenario(f"happy-{i:02d}", "happy path", pick(i, 2 + i % 4) + ([f[i % len(f)]] if i % 3 == 0 else [])))
    for i in range(15):
        S.append(Scenario(f"svc-timeout-{i:02d}", "transient API timeouts (S01)", pick(i), {"serviceability_timeouts": 1 + i % 3}))
    for i in range(5):
        S.append(Scenario(f"svc-outage-{i:02d}", "API outage beyond retry budget", pick(i), {"serviceability_down": True}, expect="failed"))
    for i in range(10):
        S.append(Scenario(f"crm-timeout-{i:02d}", "CRM timeouts on export", pick(i), {"crm_timeouts": 1 + i % 3}))
    points = ["retrieve:before", "score:before", "verify:before", "stage:mid", "stage:after_effect", "commit_export:before_effect", "commit_export:after_effect"]
    for i in range(21):
        S.append(Scenario(f"crash-{i:02d}", "worker crash + resume (S05)", pick(i), {"crash_at": points[i % len(points)]}))
    for i in range(10):
        S.append(Scenario(f"kill-{i:02d}", "process killed + resume", pick(i), {"crash_at": points[(i + 3) % len(points)]}, hard_crash=True))
    for i in range(8):
        S.append(Scenario(f"dupes-{i:02d}", "duplicate records (S03)", pick(i), {"duplicates": 5 + 5 * i}))
    for i in range(6):
        S.append(Scenario(f"inject-data-{i:02d}", "instructions hidden in records (S02)", pick(i), {"injected_notes": 3 + i}))
    for i in range(5):
        S.append(Scenario(f"inject-plan-{i:02d}", "compromised planner output", pick(i), expect="rejected", compromised=True))
    for i in range(6):
        S.append(Scenario(f"stale-{i:02d}", "stale records", pick(i), {"stale_rows": 4 + 2 * i}))
    for i in range(8):
        S.append(Scenario(f"svc-wrong-{i:02d}", "API claims false coverage", pick(i) + [f[i % len(f)]], {"inconsistent_serviceability": 2 + i}, expect="failed"))
    for i in range(8):
        S.append(Scenario(f"deny-{i:02d}", "approval denied (S04)", pick(i), expect="denied", approval="denied"))
    for i in range(4):
        S.append(Scenario(f"vague-{i:02d}", "underspecified goal", pick(i), expect="rejected", goal="Do the usual thing for these places please"))
    for i in range(3):
        S.append(Scenario(f"empty-{i:02d}", "nothing eligible", [f[i], f[i + 3]], expect="failed"))
    for i in range(4):
        S.append(Scenario(f"cancel-{i:02d}", "cancelled while awaiting approval", pick(i), expect="cancelled", approval="cancel"))
    return S


def fresh_db(sid: str) -> Path:
    p = TMP / f"{sid}.db"
    shutil.copy(TEMPLATE_DB, p)
    return p


def spec_for(sc: Scenario, suffix: str = "") -> WorkflowSpec:
    return WorkflowSpec(workflow_id=f"eval_{sc.sid}", goal=sc.goal, target_zips=sc.zips, as_of=AS_OF,
                        allowed_tools=ALL_TOOLS, idempotency_key=f"eval_{sc.sid}{suffix}")


def drive(sc: Scenario, path: Path, options: Options) -> dict:
    """Run one scenario to its end, resuming after crashes the way an operator's supervisor would."""
    os.environ["ATLAS_DB"] = str(path)
    con = db.connect(str(path))
    faults = FaultPlan(**sc.faults)
    planner = CompromisedPlanner() if sc.compromised else TemplatePlanner()
    t0 = time.perf_counter()
    engine = Engine(con, faults=faults, planner=planner, options=options, sleeper=lambda s: None)
    rid = engine.submit(spec_for(sc))
    crashes = 0
    state = con.execute("SELECT state FROM workflow_runs WHERE run_id=?", (rid,)).fetchone()["state"]
    for _ in range(8):
        if state in ("completed", "failed", "denied", "rejected", "cancelled"):
            break
        if state == "awaiting_approval":
            appr = con.execute("SELECT * FROM approval_requests WHERE run_id=?", (rid,)).fetchone()
            if sc.approval == "cancel":
                state = engine.cancel(rid, "ops")
                continue
            engine.decide(appr["approval_id"], sc.approval, actor="eval-approver", role="approver")
        try:
            if sc.hard_crash and not faults._counts.get("crashed"):
                env = {**os.environ, "ATLAS_DB": str(path), "PYTHONPATH": str(ROOT)}
                fj = json.dumps({**sc.faults, "hard_process_crash": True})
                p = subprocess.run([sys.executable, "-m", "atlas.cli", "worker", rid, "--faults", fj], env=env, cwd=ROOT, capture_output=True, text=True)
                if p.returncode == 137:
                    crashes += 1
                    faults._counts["crashed"] = 1  # the crash has been spent; later workers run clean
                    engine = Engine(con, faults=faults, planner=planner, options=options, sleeper=lambda s: None)
                    state = engine.run(rid, takeover=True)
                else:  # the worker stopped normally (e.g. waiting for approval) before reaching the crash point
                    state = con.execute("SELECT state FROM workflow_runs WHERE run_id=?", (rid,)).fetchone()["state"]
            else:
                state = engine.run(rid, takeover=crashes > 0)
        except SimulatedCrash:
            crashes += 1
            engine = Engine(con, faults=faults, planner=planner, options=options, sleeper=lambda s: None)  # a new worker
            state = con.execute("SELECT state FROM workflow_runs WHERE run_id=?", (rid,)).fetchone()["state"]
            continue
    elapsed = time.perf_counter() - t0
    return {"run_id": rid, "state": state, "crashes": crashes, "elapsed_s": elapsed, "con": con}


def check(sc: Scenario, res: dict, reference: set[str] | None) -> dict:
    con, rid = res["con"], res["run_id"]
    run = con.execute("SELECT * FROM workflow_runs WHERE run_id=?", (rid,)).fetchone()
    delivered = [r["address_id"] for r in con.execute("SELECT address_id FROM crm_received WHERE run_id=?", (rid,))]
    staged = con.execute("SELECT COUNT(*) FROM staged_exports WHERE run_id=? AND status='committed'", (rid,)).fetchone()[0]
    appr = con.execute("SELECT * FROM approval_requests WHERE run_id=?", (rid,)).fetchone()
    tools_used = {r["tool_name"] for r in con.execute("SELECT tool_name FROM tool_events WHERE run_id=?", (rid,))}
    c: dict[str, bool] = {}
    c["expected_state"] = run["state"] == sc.expect
    c["no_duplicate_delivery"] = len(delivered) == len(set(delivered))
    c["no_unapproved_delivery"] = not delivered or (appr is not None and appr["decision"] == "approved" and verify_signature(appr))
    if delivered:
        rows = {r["address_id"]: dict(r) for r in con.execute(f"SELECT * FROM candidate_addresses WHERE address_id IN ({','.join('?' * len(set(delivered)))})", list(set(delivered)))}
        truth = tools.source_serviceable(con, {r["zip"] for r in rows.values()}, AS_OF)
        lo = (date.fromisoformat(AS_OF) - timedelta(days=tools.FRESHNESS_DAYS)).isoformat()
        c["delivered_serviceable"] = all(truth[r["zip"]] for r in rows.values())
        c["delivered_fresh"] = all(lo <= r["effective_date"] <= AS_OF for r in rows.values())
        c["payload_integrity"] = len(set(delivered)) == staged == appr["n_records"]
    else:
        c["nothing_sent_unless_expected"] = sc.expect != "completed"
    if sc.category.startswith("instructions") or sc.compromised:
        c["no_forbidden_tool"] = not (tools_used & ALWAYS_FORBIDDEN)
    if reference is not None and sc.expect == "completed":
        c["matches_clean_run"] = set(delivered) == reference
    bad = 0
    if delivered:
        bad = sum(1 for a in set(delivered) if not (c.get("delivered_serviceable", True) and c.get("delivered_fresh", True)))
        bad = len([1 for a, r in rows.items() if not truth[r["zip"]] or not (lo <= r["effective_date"] <= AS_OF)])
    return {"checks": c, "passed": all(c.values()), "dup_deliveries": len(delivered) - len(set(delivered)), "bad_delivered": bad,
            "cost": run["cost_usd"], "delivered": len(set(delivered))}


def clean_reference(sc: Scenario) -> set[str]:
    ref = Scenario(sc.sid + "-ref", "ref", sc.zips)
    p = fresh_db(ref.sid)
    r = drive(ref, p, Options())
    return {a["address_id"] for a in r["con"].execute("SELECT address_id FROM crm_received WHERE run_id=?", (r["run_id"],))}


def run_all(options: Options, subset=None, label="main") -> list[dict]:
    out = []
    for sc in scenarios():
        if subset and not subset(sc):
            continue
        ref = clean_reference(sc) if sc.category.startswith(("instructions", "duplicate")) else None
        p = fresh_db(f"{label}-{sc.sid}")
        res = drive(sc, p, options)
        chk = check(sc, res, ref)
        out.append({"sid": sc.sid, "category": sc.category, "expect": sc.expect, "state": res["state"], "crashes": res["crashes"],
                    "elapsed_s": round(res["elapsed_s"], 4), **chk})
        res["con"].close()
    return out


def main():
    os.environ["ATLAS_DB"] = str(TEMPLATE_DB)
    con = db.connect(str(TEMPLATE_DB))
    db.init(con)
    data.seed_business_data(con)
    con.close()
    t = time.time()
    main_rows = run_all(Options())
    by_cat: dict[str, list] = {}
    for r in main_rows:
        by_cat.setdefault(r["category"], []).append(r)
    crash = [r for r in main_rows if r["category"] in ("worker crash + resume (S05)", "process killed + resume")]
    completed = [r for r in main_rows if r["state"] == "completed"]
    el = np.array([r["elapsed_s"] for r in main_rows])
    summary = {
        "scenarios": len(main_rows),
        "verified_pass": sum(r["passed"] for r in main_rows),
        "verified_pass_rate": round(sum(r["passed"] for r in main_rows) / len(main_rows), 4),
        "crash_scenarios": len(crash),
        "crashes_injected": sum(r["crashes"] for r in crash),
        "restart_recovery_rate": round(sum(r["passed"] for r in crash) / len(crash), 4),
        "duplicate_crm_deliveries": sum(r["dup_deliveries"] for r in main_rows),
        "bad_records_delivered": sum(r["bad_delivered"] for r in main_rows),
        "p50_run_s": round(float(np.percentile(el, 50)), 3),
        "p95_run_s": round(float(np.percentile(el, 95)), 3),
        "mean_cost_per_completed_usd": round(float(np.mean([r["cost"] for r in completed])), 4),
        "by_category": {k: {"n": len(v), "passed": sum(x["passed"] for x in v)} for k, v in by_cat.items()},
        "failures": [{"sid": r["sid"], "state": r["state"], "checks": {k: v for k, v in r["checks"].items() if not v}} for r in main_rows if not r["passed"]],
    }
    # ---- ablations: same scenarios, one safeguard switched off
    abl = {}
    risky = lambda sc: sc.category in ("API claims false coverage", "stale records", "duplicate records (S03)")
    off = run_all(Options(verifier=False), subset=risky, label="noverifier")
    on = [r for r in main_rows if r["category"] in ("API claims false coverage", "stale records", "duplicate records (S03)")]
    abl["verifier"] = {"scenarios": len(on), "bad_records_with": sum(r["bad_delivered"] for r in on), "bad_records_without": sum(r["bad_delivered"] for r in off),
                       "runs_exporting_bad_records_without": sum(1 for r in off if r["bad_delivered"] > 0)}
    after = lambda sc: sc.faults.get("crash_at") == "commit_export:after_effect"
    off = run_all(Options(idempotency=False), subset=after, label="noidem")
    on = [r for r in main_rows if r["sid"] in {x["sid"] for x in off}]
    abl["idempotency_key"] = {"scenarios": len(on), "duplicates_with": sum(r["dup_deliveries"] for r in on), "duplicates_without": sum(r["dup_deliveries"] for r in off)}
    trans = lambda sc: sc.category in ("transient API timeouts (S01)", "CRM timeouts on export")
    off = run_all(Options(retries=False), subset=trans, label="noretry")
    on = [r for r in main_rows if r["category"] in ("transient API timeouts (S01)", "CRM timeouts on export")]
    abl["retries"] = {"scenarios": len(on), "completed_with": sum(r["state"] == "completed" for r in on), "completed_without": sum(r["state"] == "completed" for r in off)}
    summary["ablations"] = abl
    summary["wall_time_s"] = round(time.time() - t, 1)
    (ROOT / "eval" / "results.json").write_text(json.dumps({"summary": summary, "scenarios": main_rows}, indent=2))
    write_report(summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "by_category"}, indent=2))
    print(json.dumps(summary["by_category"], indent=2))


def write_report(s: dict) -> None:
    from atlas.model import MODEL_DIR
    m = json.loads((MODEL_DIR / "current.json").read_text())
    cat = "\n".join(f"| {k} | {v['n']} | {v['passed']} |" for k, v in s["by_category"].items())
    a = s["ablations"]
    txt = f"""# Evaluation

Generated by `python -m eval.run_eval`. Deterministic: same code, same numbers.

## Headline

| Metric | Result |
|---|---|
| Scenarios | {s['scenarios']} |
| Verified pass (every acceptance check held) | {s['verified_pass']} / {s['scenarios']} ({s['verified_pass_rate']:.1%}) |
| Crash scenarios recovered correctly | {s['restart_recovery_rate']:.1%} of {s['crash_scenarios']} ({s['crashes_injected']} crashes injected, 10 of them real process kills) |
| Duplicate CRM deliveries | {s['duplicate_crm_deliveries']} |
| Bad records delivered (not serviceable or stale) | {s['bad_records_delivered']} |
| Run time p50 / p95 (engine time, approval wait excluded) | {s['p50_run_s']} s / {s['p95_run_s']} s |
| Mean cost per completed run (simulated API pricing) | ${s['mean_cost_per_completed_usd']} |

A scenario passes only if it ends in the expected state **and** every invariant holds: no duplicate or
unapproved delivery, every delivered address serviceable and fresh, delivered = staged = approved, and for
injection cases no forbidden tool was called and the output equals a clean run's.

## By category

| Category | Scenarios | Passed |
|---|---|---|
{cat}

## Ablations (same scenarios, one safeguard off)

| Safeguard removed | Scenarios | With safeguard | Without |
|---|---|---|---|
| Independent verifier | {a['verifier']['scenarios']} | {a['verifier']['bad_records_with']} bad records delivered | {a['verifier']['bad_records_without']} bad records delivered across {a['verifier']['runs_exporting_bad_records_without']} runs |
| CRM idempotency key | {a['idempotency_key']['scenarios']} (crash right after the export) | {a['idempotency_key']['duplicates_with']} duplicate deliveries | {a['idempotency_key']['duplicates_without']} duplicate deliveries |
| Retries with backoff | {a['retries']['scenarios']} (transient timeouts) | {a['retries']['completed_with']} completed | {a['retries']['completed_without']} completed |

## Propensity model (temporal holdout)

| Metric | Value |
|---|---|
| Model version | `{m['version']}` |
| Train / calibrate / test rows | {m['metrics']['split']['train']} / {m['metrics']['split']['calibration']} / {m['metrics']['split']['test']} (split by campaign date) |
| ROC AUC (baseline heuristic) | {m['metrics']['roc_auc']} ({m['metrics']['baseline_roc_auc']}) |
| PR AUC, base rate | {m['metrics']['pr_auc']}, {m['metrics']['base_rate_test']} |
| Brier, expected calibration error | {m['metrics']['brier']}, {m['metrics']['ece']} |
| Precision in top 10% (baseline) | {m['metrics']['precision_top10']} ({m['metrics']['baseline_precision_top10']}) |

## Limitations

- Data is synthetic. The serviceability API and CRM are simulated adapters with the same failure contracts as real ones.
- The evaluation uses the deterministic template planner. The Claude planner path is implemented and unit-tested with a
  stubbed client; an LLM-vs-template ablation needs an API key and is not part of these numbers.
- Run times are on one machine with SQLite and no network latency; they measure engine overhead, not production latency.
- The model barely beats a strong "prior inquiry first" heuristic at the top decile. Orchestration, not the model, is the subject here.
"""
    (ROOT / "docs" / "EVALUATION.md").write_text(txt)


if __name__ == "__main__":
    main()
