"""The durable executor.

Guarantees, each covered by tests and by the evaluation harness:
  * A task that already succeeded is never re-run on resume (checkpoint by task + input hash).
  * Transient tool failures retry with capped exponential backoff and jitter; exhausted retries
    go to a dead-letter table and the run fails closed with a stated cause.
  * Outward actions run only after a recorded, signed human approval whose payload hash still
    matches what is about to be sent.
  * External side effects carry an idempotency key, so a crash after the effect but before the
    bookkeeping cannot duplicate it on resume.
  * Denials, cancellations and failures compensate: staged rows are discarded, never sent.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import random
import sqlite3
import time
from dataclasses import dataclass, field

from . import db, tools
from .faults import FaultPlan, PermanentError, SimulatedCrash, TransientError
from .planner import Planner, TemplatePlanner
from .spec import PlanRejected, TaskSpec, WorkflowSpec, validate_plan

TERMINAL = {"completed", "failed", "cancelled", "denied", "rejected"}
LLM_USD_PER_1K_TOKENS = 0.006


def _sign(approval_id: str, decision: str, actor: str, p_hash: str) -> str:
    key = os.environ.get("ATLAS_SIGNING_KEY", "dev-only-signing-key").encode()
    return hmac.new(key, f"{approval_id}|{decision}|{actor}|{p_hash}".encode(), hashlib.sha256).hexdigest()


def verify_signature(row: sqlite3.Row) -> bool:
    return hmac.compare_digest(row["signature"] or "", _sign(row["approval_id"], row["decision"], row["actor"], row["payload_hash"]))


@dataclass
class Options:
    verifier: bool = True        # ablation switch: run the independent verifier
    idempotency: bool = True     # ablation switch: stable idempotency key on the CRM call
    retries: bool = True         # ablation switch: retry transient failures
    lease_s: float = 30.0


@dataclass
class Engine:
    con: sqlite3.Connection
    faults: FaultPlan = field(default_factory=FaultPlan)
    planner: Planner = field(default_factory=TemplatePlanner)
    options: Options = field(default_factory=Options)
    sleeper: callable = time.sleep
    worker_id: str = field(default_factory=lambda: db.new_id("wkr"))
    seed: int = 0

    # ------------------------------------------------------------------ submission
    def submit(self, spec: WorkflowSpec, actor: str = "system") -> str:
        """Validate, plan and enqueue. Submitting the same idempotency key twice returns the first run."""
        prior = self.con.execute("SELECT run_id FROM workflow_runs WHERE idempotency_key=?", (spec.idempotency_key,)).fetchone()
        if prior:
            return prior["run_id"]
        run_id = db.new_id("run")
        now = time.time()
        state, cause = "queued", None
        try:
            tasks = self.planner.plan(spec)
            validate_plan(spec, tasks)
            spec = spec.model_copy(update={"tasks": tasks})
        except PlanRejected as e:
            state, cause = "rejected", f"plan_rejected: {e}"
        tokens = getattr(self.planner, "tokens_used", 0)
        with db.tx(self.con):
            self.con.execute(
                "INSERT INTO workflow_runs(run_id, workflow_id, idempotency_key, spec_json, spec_digest, spec_version, state, created_at, updated_at, failure_cause, tokens, cost_usd) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (run_id, spec.workflow_id, spec.idempotency_key, spec.model_dump_json(), spec.digest(), spec.spec_version, state, now, now, cause, tokens, tokens / 1000 * LLM_USD_PER_1K_TOKENS))
            db.audit(self.con, run_id, actor, "submitted", {"state": state, "planner": self.planner.name, "cause": cause})
        return run_id

    # ------------------------------------------------------------------ helpers
    def _run(self, run_id: str) -> sqlite3.Row:
        return self.con.execute("SELECT * FROM workflow_runs WHERE run_id=?", (run_id,)).fetchone()

    def _set_state(self, run_id: str, state: str, cause: str | None = None) -> None:
        now = time.time()
        self.con.execute("UPDATE workflow_runs SET state=?, updated_at=?, failure_cause=COALESCE(?, failure_cause), completed_at=CASE WHEN ? THEN ? ELSE completed_at END WHERE run_id=?",
                         (state, now, cause, state in TERMINAL, now, run_id))
        db.audit(self.con, run_id, self.worker_id, f"state:{state}", cause)

    def _claim(self, run_id: str, takeover: bool) -> bool:
        now = time.time()
        with db.tx(self.con):
            r = self._run(run_id)
            if r["lease_owner"] and r["lease_owner"] != self.worker_id and (r["lease_until"] or 0) > now and not takeover:
                return False
            self.con.execute("UPDATE workflow_runs SET lease_owner=?, lease_until=? WHERE run_id=?", (self.worker_id, now + self.options.lease_s, run_id))
        return True

    def _release(self, run_id: str) -> None:
        self.con.execute("UPDATE workflow_runs SET lease_owner=NULL, lease_until=NULL WHERE run_id=?", (run_id,))

    def _input_hash(self, spec: WorkflowSpec, t: TaskSpec, outs: dict) -> str:
        deps = {d: hashlib.sha256(json.dumps(outs.get(d), sort_keys=True, default=str).encode()).hexdigest() for d in t.depends_on}
        return hashlib.sha256(json.dumps([spec.digest(), t.name, t.tool, deps], sort_keys=True).encode()).hexdigest()

    def _checkpoint(self, run_id: str, name: str) -> dict | None:
        row = self.con.execute("SELECT a.payload_json FROM task_runs t JOIN artifacts a ON a.artifact_id=t.output_ref WHERE t.run_id=? AND t.name=? AND t.status='succeeded' ORDER BY t.attempt DESC LIMIT 1", (run_id, name)).fetchone()
        return json.loads(row["payload_json"]) if row else None

    def _event(self, run_id: str, task: str, tool: str, attempt: int, t0: float, outcome: str, code: str | None, cost: float = 0.0, prov: str | None = None) -> None:
        self.con.execute("INSERT INTO tool_events VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                         (db.new_id("evt"), run_id, task, tool, attempt, (time.perf_counter() - t0) * 1000, outcome, code, cost, prov, time.time()))
        if cost:
            self.con.execute("UPDATE workflow_runs SET cost_usd = cost_usd + ? WHERE run_id=?", (cost, run_id))

    def compensate(self, run_id: str, why: str) -> int:
        n = self.con.execute("UPDATE staged_exports SET status='discarded' WHERE run_id=? AND status='staged'", (run_id,)).rowcount
        db.audit(self.con, run_id, self.worker_id, "compensated", {"discarded": n, "why": why})
        return n

    # ------------------------------------------------------------------ execution
    def run(self, run_id: str, takeover: bool = False) -> str:
        r = self._run(run_id)
        if r["state"] in TERMINAL:
            return r["state"]
        if not self._claim(run_id, takeover):
            return r["state"]
        spec = WorkflowSpec.model_validate_json(r["spec_json"])
        # A worker that died mid-task leaves a 'running' row behind; record it as lost before retrying.
        lost = self.con.execute("UPDATE task_runs SET status='failed', error_code='worker_lost', finished_at=? WHERE run_id=? AND status='running'", (time.time(), run_id)).rowcount
        if lost:
            db.audit(self.con, run_id, self.worker_id, "resumed_after_worker_loss", {"lost_tasks": lost})
        if r["state"] in ("queued", "running"):
            self._set_state(run_id, "running")
        outs: dict = {}
        rng = random.Random(f"{self.seed}:{run_id}")
        try:
            for t in spec.tasks:
                cur = self._run(run_id)
                if cur["state"] == "cancel_requested":
                    self.compensate(run_id, "cancelled")
                    self._set_state(run_id, "cancelled", "cancelled_by_user")
                    return "cancelled"
                if time.time() - cur["created_at"] > spec.budget.max_seconds or cur["cost_usd"] > spec.budget.max_usd or cur["tokens"] > spec.budget.max_tokens:
                    self.compensate(run_id, "budget")
                    self._set_state(run_id, "failed", "budget_exceeded")
                    return "failed"
                done = self._checkpoint(run_id, t.name)
                if done is not None:
                    outs[t.name] = done
                    continue
                result = self._execute(run_id, spec, t, outs, rng)
                if isinstance(result, str):  # the task ended the run (pause or terminal)
                    return result
                outs[t.name] = result
            self._set_state(run_id, "completed")
            return "completed"
        finally:
            self._release(run_id)

    def _execute(self, run_id: str, spec: WorkflowSpec, t: TaskSpec, outs: dict, rng: random.Random):
        attempt_base = self.con.execute("SELECT COALESCE(MAX(attempt),0) FROM task_runs WHERE run_id=? AND name=?", (run_id, t.name)).fetchone()[0]
        max_attempts = spec.retry.max_attempts if self.options.retries else 1
        ih = self._input_hash(spec, t, outs)
        for k in range(1, max_attempts + 1):
            attempt = attempt_base + k
            task_id = db.new_id("tsk")
            self.con.execute("INSERT INTO task_runs(task_id, run_id, name, tool, attempt, status, input_hash, started_at) VALUES (?,?,?,?,?,?,?,?)",
                             (task_id, run_id, t.name, t.tool, attempt, "running", ih, time.time()))
            t0 = time.perf_counter()
            try:
                self.faults.maybe_crash(t.name, "before")
                out = self._call(run_id, spec, t, outs, attempt)
                self._event(run_id, t.name, t.tool, attempt, t0, "ok", None, out.pop("_cost", 0.0) if isinstance(out, dict) else 0.0)
            except TransientError as e:
                self._event(run_id, t.name, t.tool, attempt, t0, "error", e.code)
                self.con.execute("UPDATE task_runs SET status='failed', error_code=?, finished_at=? WHERE task_id=?", (e.code, time.time(), task_id))
                if k < max_attempts:
                    delay = min(spec.retry.max_delay_s, spec.retry.base_delay_s * 2 ** (k - 1)) * rng.uniform(0.5, 1.0)
                    db.audit(self.con, run_id, self.worker_id, "retry_scheduled", {"task": t.name, "attempt": attempt, "delay_s": round(delay, 3)})
                    self.sleeper(delay)
                    continue
                self.con.execute("UPDATE task_runs SET status='dead_letter' WHERE task_id=?", (task_id,))
                self.con.execute("INSERT INTO dead_letters VALUES (?,?,?,?,?)", (task_id, run_id, t.name, f"{e.code}: {e}", time.time()))
                self.compensate(run_id, "dead_letter")
                self._set_state(run_id, "failed", f"dead_letter:{t.name}:{e.code}")
                return "failed"
            except (PermanentError, PlanRejected) as e:
                self._event(run_id, t.name, t.tool, attempt, t0, "error", "permanent")
                self.con.execute("UPDATE task_runs SET status='failed', error_code='permanent', finished_at=? WHERE task_id=?", (time.time(), task_id))
                self.compensate(run_id, "permanent_error")
                self._set_state(run_id, "failed", f"permanent:{t.name}:{e}")
                return "failed"
            if isinstance(out, str):  # control flow: pause or terminal state
                status = "failed" if out in ("failed", "denied") else "paused"
                self.con.execute("UPDATE task_runs SET status=?, error_code=?, finished_at=? WHERE task_id=?",
                                 (status, out if status == "failed" else None, time.time(), task_id))
                return out
            payload = json.dumps(out, default=str)
            art = db.new_id("art")
            with db.tx(self.con):
                self.con.execute("INSERT INTO artifacts VALUES (?,?,?,?,?,?)", (art, run_id, t.name, hashlib.sha256(payload.encode()).hexdigest(), payload, time.time()))
                self.con.execute("UPDATE task_runs SET status='succeeded', output_ref=?, finished_at=? WHERE task_id=?", (art, time.time(), task_id))
            return out
        return "failed"

    def _call(self, run_id: str, spec: WorkflowSpec, t: TaskSpec, outs: dict, attempt: int):
        c, f = self.con, self.faults
        if t.tool == "sql_read":
            return {"rows": tools.sql_read(c, spec.target_zips, spec.as_of, f)}
        if t.tool == "serviceability_api":
            rows = outs["retrieve"]["rows"]
            svc = tools.serviceability_api(c, rows, spec.as_of, f)
            return {"svc": svc, "_cost": len(rows) * tools.SERVICEABILITY_COST_PER_ADDR}
        if t.tool == "rules_engine":
            rows, stats = tools.rules_engine(outs["retrieve"]["rows"], outs["check_serviceability"]["svc"], spec.as_of)
            return {"rows": rows, "stats": stats}
        if t.tool == "propensity_score":
            rows, ver = tools.propensity_score(outs["apply_rules"]["rows"])
            rows = sorted([r for r in rows if r["p_conversion"] >= spec.min_score], key=lambda r: -r["p_conversion"])[: spec.max_export_rows]
            return {"rows": rows, "model_version": ver}
        if t.tool == "verifier":
            rows = outs["score"]["rows"]
            if not self.options.verifier:
                return {"failed": [], "skipped": True}
            failed = tools.verifier(c, rows, spec.checks, spec.as_of, spec.max_export_rows)
            if failed:
                self.compensate(run_id, "verification_failed")
                self._set_state(run_id, "failed", "verification_failed:" + ",".join(failed))
                return "failed"
            return {"failed": []}
        if t.tool == "stage_export":
            rows, ver = outs["score"]["rows"], outs["score"]["model_version"]
            f.maybe_crash(t.name, "mid")
            n = tools.stage_export(c, run_id, rows, ver)
            f.maybe_crash(t.name, "after_effect")
            return {"staged": n, "payload_hash": tools.payload_hash(rows, ver)}
        if t.tool == "request_approval":
            return self._request_approval(run_id, outs)
        if t.tool == "commit_export":
            return self._commit(run_id, spec, outs, attempt)
        raise PermanentError(f"no adapter for {t.tool}")

    # ------------------------------------------------------------------ approvals
    def _request_approval(self, run_id: str, outs: dict):
        appr = self.con.execute("SELECT * FROM approval_requests WHERE run_id=?", (run_id,)).fetchone()
        if appr is None:
            rows = outs["score"]["rows"]
            by_zip: dict[str, int] = {}
            for r in rows:
                by_zip[r["zip"]] = by_zip.get(r["zip"], 0) + 1
            diff = {"add": [{"address_id": r["address_id"], "zip": r["zip"], "p": round(r["p_conversion"], 4)} for r in rows],
                    "summary": {"n": len(rows), "by_zip": by_zip, "mean_p": round(sum(r["p_conversion"] for r in rows) / max(1, len(rows)), 4),
                                "model_version": outs["score"]["model_version"]}}
            aid = db.new_id("apr")
            self.con.execute("INSERT INTO approval_requests(approval_id, run_id, proposed_diff, payload_hash, n_records, created_at) VALUES (?,?,?,?,?,?)",
                             (aid, run_id, json.dumps(diff), outs["stage"]["payload_hash"], len(rows), time.time()))
            db.audit(self.con, run_id, self.worker_id, "approval_requested", {"approval_id": aid, "n": len(rows)})
            appr = self.con.execute("SELECT * FROM approval_requests WHERE run_id=?", (run_id,)).fetchone()
        if appr["decision"] is None:
            self._set_state(run_id, "awaiting_approval")
            return "awaiting_approval"
        return {"approval_id": appr["approval_id"], "decision": appr["decision"]}

    def decide(self, approval_id: str, decision: str, actor: str, role: str, reason: str = "") -> str:
        if role != "approver":
            raise PermissionError("only the approver role can decide")
        if decision not in ("approved", "denied"):
            raise ValueError("decision must be approved or denied")
        with db.tx(self.con):
            a = self.con.execute("SELECT * FROM approval_requests WHERE approval_id=?", (approval_id,)).fetchone()
            if a is None:
                raise KeyError(approval_id)
            if a["decision"] is not None:
                return a["decision"]  # decisions are final and idempotent
            sig = _sign(approval_id, decision, actor, a["payload_hash"])
            self.con.execute("UPDATE approval_requests SET decision=?, actor=?, reason=?, signature=?, decided_at=? WHERE approval_id=?",
                             (decision, actor, reason, sig, time.time(), approval_id))
            db.audit(self.con, a["run_id"], actor, f"approval:{decision}", {"approval_id": approval_id, "payload_hash": a["payload_hash"], "reason": reason})
            self.con.execute("UPDATE workflow_runs SET state='queued', updated_at=? WHERE run_id=? AND state='awaiting_approval'", (time.time(), a["run_id"]))
        return decision

    def _commit(self, run_id: str, spec: WorkflowSpec, outs: dict, attempt: int):
        appr = self.con.execute("SELECT * FROM approval_requests WHERE run_id=?", (run_id,)).fetchone()
        if appr is None or appr["decision"] is None:
            raise PermanentError("commit_export reached without a decision")  # never send unapproved
        if not verify_signature(appr):
            raise PermanentError("approval signature invalid")
        if appr["decision"] == "denied":
            self.compensate(run_id, "approval_denied")
            self._set_state(run_id, "denied", f"denied_by:{appr['actor']}")
            return "denied"
        rows = [r for r in outs["score"]["rows"]]
        p_hash = tools.payload_hash(rows, outs["score"]["model_version"])
        if p_hash != appr["payload_hash"]:
            raise PermanentError("payload changed after approval")
        key = f"{spec.idempotency_key}:{p_hash[:16]}" if self.options.idempotency else f"{spec.idempotency_key}:{db.new_id('try')}"
        self.faults.maybe_crash("commit_export", "before_effect")
        res = tools.crm_commit(self.con, key, run_id, rows, p_hash, self.faults)
        self.faults.maybe_crash("commit_export", "after_effect")
        self.con.execute("UPDATE staged_exports SET status='committed' WHERE run_id=? AND status='staged'", (run_id,))
        db.audit(self.con, run_id, self.worker_id, "export_committed", {**res, "idempotency_key": key})
        return res

    def cancel(self, run_id: str, actor: str) -> str:
        r = self._run(run_id)
        if r["state"] in TERMINAL:
            return r["state"]
        if r["lease_owner"] and (r["lease_until"] or 0) > time.time():
            self.con.execute("UPDATE workflow_runs SET state='cancel_requested' WHERE run_id=?", (run_id,))
            db.audit(self.con, run_id, actor, "cancel_requested")
            return "cancel_requested"
        self.compensate(run_id, "cancelled")
        self._set_state(run_id, "cancelled", f"cancelled_by:{actor}")
        return "cancelled"
