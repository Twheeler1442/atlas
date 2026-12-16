"""ATLAS application service: the one place commands are validated, authorized and recorded.

The CLI and the HTTP API are thin shells over this class. Nothing here trusts the caller's view of state:
every command re-reads the stored state and goes through the state machines and the policy checks.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd

from atlas.config import Settings, get_settings
from atlas.contracts import (
    BLOCKING_SEVERITIES,
    ActionKind,
    AutonomyMode,
    Disposition,
    EventKind,
    Finding,
    FindingStatus,
    MissionContract,
    RunState,
    Sensitivity,
    Severity,
    SplitStrategy,
    TaskKind,
    TaskState,
)
from atlas.coordinator import (
    Plan,
    PlannedTask,
    TaskQueue,
    build_experiment_plan,
    emit,
    set_run_state,
    validate_plan,
)
from atlas.coordinator.plan import Dependency
from atlas.data_engine.ingest import IngestionError, parse_bytes, parser_config, schema_of, validate_upload
from atlas.data_engine.investigate import investigate as run_investigation
from atlas.data_engine.profile import parse_datetime, profile_frame
from atlas.evidence import ArtifactStore
from atlas.evidence.reproduce import compare_manifests
from atlas.explain import explain
from atlas.metadata import Database, dumps, new_id, utcnow


def _d(ts) -> str | None:
    return None if ts is None or pd.isna(ts) else ts.strftime("%Y-%m-%d")


class CommandRejected(ValueError):
    """A command that the current state or policy does not allow. Carries every reason."""

    def __init__(self, reasons: list[str] | str):
        self.reasons = [reasons] if isinstance(reasons, str) else list(reasons)
        super().__init__("; ".join(self.reasons))


class Atlas:
    def __init__(self, settings: Settings | None = None, n_resamples: int = 200):
        self.settings = settings or get_settings()
        self.db = Database(self.settings.db_path)
        self.db.migrate()
        self.store = ArtifactStore(self.settings.artifact_root, self.db)
        self.queue = TaskQueue(self.db, self.settings.lease_seconds)
        self.n_resamples = n_resamples
        self._frames: dict[str, pd.DataFrame] = {}

    # ------------------------------------------------------------------ projects

    def ensure_project(self, name: str, owner: str = "local") -> str:
        row = self.db.one("SELECT id FROM projects WHERE name = ?", (name,))
        if row:
            return row["id"]
        pid = new_id("proj")
        with self.db.tx() as conn:
            conn.execute(
                "INSERT INTO projects(id, owner, name, created_at) VALUES (?,?,?,?)",
                (pid, owner, name, utcnow()),
            )
        return pid

    def project(self, project_id: str) -> dict[str, Any]:
        row = self.db.one("SELECT * FROM projects WHERE id = ?", (project_id,))
        if row is None:
            raise KeyError(project_id)
        runs = self.db.all(
            """SELECT r.id, r.mission_version_id, r.state, r.outcome, r.created_at,
                      (SELECT t0.run_id FROM trials t JOIN trials t0 ON t0.id = t.reproduces_trial_id
                        WHERE t.run_id = r.id LIMIT 1) AS reproduces_run_id,
                      (SELECT json_extract(p.config_json, '$.purpose') FROM plans p WHERE p.id = r.plan_id) AS purpose
               FROM runs r WHERE r.project_id = ? ORDER BY r.created_at DESC""",
            (project_id,),
        )
        out = []
        for r in runs:
            d = dict(r)
            d["kind"] = (
                "reproduction" if d.pop("purpose") == "reproduction" or d["reproduces_run_id"] else "analysis"
            )
            out.append(d)
        return {**dict(row), "runs": out}

    # ------------------------------------------------------------------ datasets

    def ingest(
        self,
        project_id: str,
        filename: str,
        data: bytes,
        *,
        logical_name: str | None = None,
        source_type: str = "upload",
        parents: list[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        name, fmt, digest = validate_upload(filename, data, self.settings)
        existing = self.db.one(
            "SELECT * FROM dataset_versions WHERE project_id = ? AND content_hash = ?", (project_id, digest)
        )
        if existing:
            return {**dict(existing), "duplicate_of": existing["id"]}
        config = parser_config(fmt)
        df = parse_bytes(data, config, self.settings)  # raises IngestionError; nothing is registered
        logical = logical_name or name.rsplit(".", 1)[0]
        with self.db.tx() as conn:
            ds = conn.execute(
                "SELECT id FROM datasets WHERE project_id = ? AND logical_name = ?", (project_id, logical)
            ).fetchone()
            dataset_id = ds["id"] if ds else new_id("ds")
            if not ds:
                conn.execute(
                    "INSERT INTO datasets(id, project_id, logical_name, source_type, created_at) VALUES (?,?,?,?,?)",
                    (dataset_id, project_id, logical, source_type, utcnow()),
                )
            art = self.store.put_bytes(
                conn,
                project_id=project_id,
                type="raw_dataset",
                data=data,
                media_type="text/csv" if fmt == "csv" else "application/vnd.apache.parquet",
                sensitivity=Sensitivity.LOCAL_ONLY,
                meta={"filename": name, "source_type": source_type},
                parents=parents,
            )
            dv_id = new_id("dsv")
            conn.execute(
                """INSERT INTO dataset_versions(id, dataset_id, project_id, content_hash, source_artifact_id, filename, format,
                                                n_rows, n_columns, schema_json, parser_json, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    dv_id,
                    dataset_id,
                    project_id,
                    digest,
                    art,
                    name,
                    fmt,
                    len(df),
                    df.shape[1],
                    dumps(schema_of(df)),
                    dumps(config),
                    utcnow(),
                ),
            )
            emit(
                conn,
                project_id=project_id,
                kind=EventKind.DATASET_INGESTED,
                source="data_worker",
                correlation_id=dv_id,
                payload={
                    "dataset_version_id": dv_id,
                    "content_hash": digest,
                    "rows": len(df),
                    "columns": df.shape[1],
                },
            )
        return dict(self.db.one("SELECT * FROM dataset_versions WHERE id = ?", (dv_id,))) | {
            "duplicate_of": None
        }

    def load_frame(self, dataset_version_id: str) -> pd.DataFrame:
        if dataset_version_id not in self._frames:
            dv = self.db.one("SELECT * FROM dataset_versions WHERE id = ?", (dataset_version_id,))
            if dv is None:
                raise KeyError(dataset_version_id)
            data = self.store.get_bytes(dv["source_artifact_id"])  # re-hashes; refuses tampered bytes
            self._frames[dataset_version_id] = parse_bytes(data, json.loads(dv["parser_json"]), self.settings)
            if len(self._frames) > 4:
                self._frames.pop(next(iter(self._frames)))
        return self._frames[dataset_version_id].copy()

    def derive_deduplicated(self, dataset_version_id: str, actor: str) -> dict[str, Any]:
        """A new dataset version without exact duplicate rows. The source version is never edited."""
        dv = self.db.one("SELECT * FROM dataset_versions WHERE id = ?", (dataset_version_id,))
        df = self.load_frame(dataset_version_id)
        dedup = df.drop_duplicates(keep="first")
        data = dedup.to_csv(index=False, lineterminator="\n").encode()
        stem = dv["filename"].rsplit(".", 1)[0]
        ds = self.db.one("SELECT logical_name FROM datasets WHERE id = ?", (dv["dataset_id"],))
        return self.ingest(
            dv["project_id"],
            f"{stem}.dedup.csv",
            data,
            logical_name=ds["logical_name"],
            source_type=f"derived:dedupe_exact_rows by {actor}",
            parents=[(dv["source_artifact_id"], "deduplicated_from")],
        )

    # ------------------------------------------------------------------ missions

    def create_mission_version(
        self, project_id: str, contract: MissionContract | dict, *, created_by: str, reason: str
    ) -> dict[str, Any]:
        c = contract if isinstance(contract, MissionContract) else MissionContract.model_validate(contract)
        dv = self.db.one(
            "SELECT * FROM dataset_versions WHERE id = ? AND project_id = ?",
            (c.dataset_version_id, project_id),
        )
        if dv is None:
            raise CommandRejected(f"dataset version {c.dataset_version_id} is not in this project")
        cols = {s["name"] for s in json.loads(dv["schema_json"])}
        missing = [
            x for x in (c.target, c.entity_key, c.prediction_timestamp, *c.excluded_features) if x not in cols
        ]
        if c.validation.group_key and c.validation.group_key not in cols:
            missing.append(c.validation.group_key)
        if missing:
            raise CommandRejected([f"column {m!r} is not in the dataset" for m in missing])
        with self.db.tx() as conn:
            m = conn.execute(
                "SELECT * FROM missions WHERE project_id = ? AND name = ?", (project_id, c.mission_id)
            ).fetchone()
            if m is None:
                if c.version != 1:
                    raise CommandRejected("a new mission starts at version 1")
                mission_id = new_id("msn")
                conn.execute(
                    "INSERT INTO missions(id, project_id, name, current_version, status) VALUES (?,?,?,?,?)",
                    (mission_id, project_id, c.mission_id, 1, "active"),
                )
            else:
                mission_id = m["id"]
                if c.version != m["current_version"] + 1:
                    raise CommandRejected(f"expected version {m['current_version'] + 1}, got {c.version}")
                conn.execute("UPDATE missions SET current_version = ? WHERE id = ?", (c.version, mission_id))
            mv_id = new_id("msv")
            payload = c.model_dump(mode="json")
            conn.execute(
                """INSERT INTO mission_versions(id, mission_id, version, dataset_version_id, contract_json, contract_hash,
                                                change_reason, created_by, created_at) VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    mv_id,
                    mission_id,
                    c.version,
                    c.dataset_version_id,
                    dumps(payload),
                    hashlib.sha256(dumps(payload).encode()).hexdigest(),
                    reason,
                    created_by,
                    utcnow(),
                ),
            )
            emit(
                conn,
                project_id=project_id,
                kind=EventKind.MISSION_VERSIONED,
                source="api",
                correlation_id=mv_id,
                payload={"mission_id": c.mission_id, "version": c.version, "mission_version_id": mv_id},
            )
        return self.mission_version(mv_id)

    def mission_version(self, mission_version_id: str) -> dict[str, Any]:
        row = self.db.one(
            """SELECT mv.*, m.project_id, m.name AS mission_name FROM mission_versions mv
               JOIN missions m ON m.id = mv.mission_id WHERE mv.id = ?""",
            (mission_version_id,),
        )
        if row is None:
            raise KeyError(mission_version_id)
        out = dict(row)
        out["contract"] = json.loads(row["contract_json"])
        return out

    def contract(self, mission_version_id: str) -> MissionContract:
        return MissionContract.model_validate(self.mission_version(mission_version_id)["contract"])

    # ------------------------------------------------------------------ investigation

    def investigate(self, mission_version_id: str) -> dict[str, Any]:
        mv = self.mission_version(mission_version_id)
        c = MissionContract.model_validate(mv["contract"])
        df = self.load_frame(c.dataset_version_id)
        profile = profile_frame(
            df,
            target=c.target,
            entity_key=c.entity_key,
            prediction_timestamp=c.prediction_timestamp,
            positive_label=c.positive_label,
        )
        ctx = {"dataset_version_id": c.dataset_version_id, "mission_version_id": mission_version_id}
        findings = run_investigation(df, profile, c, ctx)
        excluded = set(c.excluded_features)
        prior = self._prior_dispositions(mv)
        resolved: list[Finding] = []
        carried: list[tuple[str, str]] = []
        for f in findings:
            if f.proposed_action.kind == ActionKind.EXCLUDE_FEATURE and f.proposed_action.column in excluded:
                f = f.model_copy(
                    update={
                        "status": FindingStatus.ACCEPTED,
                        "evidence": {
                            **f.evidence,
                            "addressed_by": f"mission contract v{c.version} excludes {f.proposed_action.column}",
                        },
                    }
                )
            elif (key := (f.check, tuple(f.affected_columns))) in prior:
                old_id, old_status = prior[key]
                f = f.model_copy(
                    update={
                        "status": FindingStatus(old_status),
                        "evidence": {
                            **f.evidence,
                            "carried_forward_from": old_id,
                            "note": "disposition carried forward from the previous mission version; evidence recomputed here",
                        },
                    }
                )
                carried.append((f.finding_id, old_id))
            resolved.append(f)
        dv = self.db.one("SELECT * FROM dataset_versions WHERE id = ?", (c.dataset_version_id,))
        with self.db.tx() as conn:
            art = self.store.put_json(
                conn,
                profile,
                project_id=mv["project_id"],
                type="dataset_profile",
                sensitivity=Sensitivity.INTERNAL,
                parents=[(dv["source_artifact_id"], "profiles")],
                meta={"mission_version_id": mission_version_id},
            )
            conn.execute(
                "INSERT INTO profiles(id, dataset_version_id, mission_version_id, artifact_id, created_at) VALUES (?,?,?,?,?)",
                (new_id("prof"), c.dataset_version_id, mission_version_id, art, utcnow()),
            )
            new_count = 0
            for f in resolved:
                cur = conn.execute(
                    """INSERT OR IGNORE INTO findings(id, project_id, dataset_version_id, mission_version_id, agent_role, check_name,
                                                      severity, status, summary, finding_json, created_at, updated_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        f.finding_id,
                        mv["project_id"],
                        f.dataset_version_id,
                        mission_version_id,
                        f.agent_role,
                        f.check,
                        f.severity.value,
                        f.status.value,
                        f.summary,
                        f.model_dump_json(),
                        utcnow(),
                        utcnow(),
                    ),
                )
                if cur.rowcount:
                    new_count += 1
                    emit(
                        conn,
                        project_id=mv["project_id"],
                        kind=EventKind.FINDING_CREATED,
                        source=f.agent_role,
                        correlation_id=f.finding_id,
                        payload={"finding_id": f.finding_id, "check": f.check, "severity": f.severity.value},
                    )
            for fid, old_id in carried:
                conn.execute(
                    """INSERT INTO decisions(id, project_id, run_id, actor, action, scope_json, evidence_ids_json, policy_outcome,
                                             rationale, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (
                        new_id("dec"),
                        mv["project_id"],
                        None,
                        "policy:carry_forward",
                        "finding.carry_forward",
                        dumps({"finding_id": fid, "from": old_id}),
                        dumps([fid, old_id]),
                        "allowed",
                        "same check and columns as a finding already dispositioned on the previous mission version",
                        utcnow(),
                    ),
                )
            emit(
                conn,
                project_id=mv["project_id"],
                kind=EventKind.DATASET_PROFILED,
                source="data_worker",
                payload={
                    "dataset_version_id": c.dataset_version_id,
                    "profile_artifact_id": art,
                    "finding_count": len(resolved),
                },
            )
        return {"profile_artifact_id": art, "findings": self.findings(mission_version_id)}

    def _prior_dispositions(self, mv: dict[str, Any]) -> dict[tuple[str, tuple[str, ...]], tuple[str, str]]:
        """Justified or dismissed findings on the previous version of the same mission."""
        prev = self.db.one(
            "SELECT id FROM mission_versions WHERE mission_id = ? AND version = ?",
            (mv["mission_id"], mv["version"] - 1),
        )
        if prev is None:
            return {}
        out = {}
        for f in self.findings(prev["id"]):
            if f["status"] in (FindingStatus.JUSTIFIED, FindingStatus.DISMISSED):
                out[(f["check"], tuple(f["affected_columns"]))] = (f["finding_id"], f["status"])
        return out

    def findings(self, mission_version_id: str) -> list[dict[str, Any]]:
        order = {
            s.value: i
            for i, s in enumerate(
                [Severity.CRITICAL, Severity.HIGH, Severity.MEDIUM, Severity.LOW, Severity.INFO]
            )
        }
        rows = self.db.all("SELECT * FROM findings WHERE mission_version_id = ?", (mission_version_id,))
        out = []
        for r in rows:
            f = json.loads(r["finding_json"])
            f["status"] = r["status"]
            f["explanation"] = explain(f)
            out.append(f)
        return sorted(out, key=lambda f: (order[f["severity"]], f["check"], f["finding_id"]))

    def disposition(self, finding_id: str, disposition: Disposition) -> dict[str, Any]:
        with self.db.tx() as conn:
            row = conn.execute("SELECT * FROM findings WHERE id = ?", (finding_id,)).fetchone()
            if row is None:
                raise KeyError(finding_id)
            if row["status"] != FindingStatus.OPEN:
                raise CommandRejected(f"finding {finding_id} is already {row['status']}")
            conn.execute(
                "UPDATE findings SET status = ?, updated_at = ? WHERE id = ? AND status = 'open'",
                (disposition.status.value, utcnow(), finding_id),
            )
            conn.execute(
                """INSERT INTO decisions(id, project_id, run_id, actor, action, scope_json, evidence_ids_json, policy_outcome,
                                         rationale, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    new_id("dec"),
                    row["project_id"],
                    None,
                    disposition.actor,
                    f"finding.{disposition.status.value}",
                    dumps({"finding_id": finding_id, "mission_version_id": row["mission_version_id"]}),
                    dumps([finding_id]),
                    "allowed",
                    disposition.rationale,
                    utcnow(),
                ),
            )
            emit(
                conn,
                project_id=row["project_id"],
                kind=EventKind.FINDING_DISPOSITIONED,
                source="user",
                correlation_id=finding_id,
                payload={
                    "finding_id": finding_id,
                    "status": disposition.status.value,
                    "actor": disposition.actor,
                },
            )
        return next(f for f in self.findings(row["mission_version_id"]) if f["finding_id"] == finding_id)

    def apply_accepted_findings(self, mission_version_id: str, actor: str) -> dict[str, Any] | None:
        """Turn accepted findings into a new mission version (and a derived dataset version for deduplication)."""
        mv = self.mission_version(mission_version_id)
        c = MissionContract.model_validate(mv["contract"])
        accepted = [f for f in self.findings(mission_version_id) if f["status"] == FindingStatus.ACCEPTED]
        new_excluded = list(c.excluded_features)
        applied = []
        dataset_version_id = c.dataset_version_id
        validation = c.validation.model_dump()
        for f in accepted:
            act = f["proposed_action"]
            if act["kind"] == ActionKind.EXCLUDE_FEATURE and act["column"] not in new_excluded:
                new_excluded.append(act["column"])
                applied.append(f"exclude {act['column']} ({f['check']}, {f['finding_id']})")
            elif act["kind"] == ActionKind.DEDUPLICATE_ROWS and dataset_version_id == c.dataset_version_id:
                derived = self.derive_deduplicated(c.dataset_version_id, actor)
                dataset_version_id = derived["id"]
                applied.append(
                    f"deduplicate rows -> dataset version {dataset_version_id} ({f['finding_id']})"
                )
            elif (
                act["kind"] == ActionKind.CHANGE_SPLIT_STRATEGY
                and validation["strategy"] != SplitStrategy.GROUP
            ):
                # keep every row of an entity on one side of each split
                validation.update(strategy=SplitStrategy.GROUP.value, group_key=c.entity_key)
                applied.append(f"group split on {c.entity_key} ({f['check']}, {f['finding_id']})")
        if not applied:
            return None
        new = c.with_changes(
            excluded_features=new_excluded, dataset_version_id=dataset_version_id, validation=validation
        )
        created = self.create_mission_version(
            mv["project_id"], new, created_by=actor, reason="; ".join(applied)
        )
        self.investigate(created["id"])
        return created

    # ------------------------------------------------------------------ readiness and run selection

    ACTIVE_STATES = (
        RunState.DRAFT,
        RunState.INVESTIGATING,
        RunState.REVIEW,
        RunState.RUNNING,
        RunState.FINAL_TEST,
    )

    def active_run(self, mission_version_id: str) -> dict[str, Any] | None:
        """A non-reproduction run of this mission version that is still working."""
        rows = self.db.all(
            "SELECT id, state, plan_id FROM runs WHERE mission_version_id = ? ORDER BY created_at DESC",
            (mission_version_id,),
        )
        for r in rows:
            if RunState(r["state"]) not in self.ACTIVE_STATES:
                continue
            plan = (
                self.db.one("SELECT config_json FROM plans WHERE id = ?", (r["plan_id"],))
                if r["plan_id"]
                else None
            )
            if plan and json.loads(plan["config_json"]).get("purpose") == "reproduction":
                continue
            return dict(r)
        return None

    def readiness(self, mission_version_id: str) -> dict[str, Any]:
        """One server-side answer to "can I train this version, and if not, what is the next step?"."""
        c = self.contract(mission_version_id)
        findings = self.findings(mission_version_id)
        investigated = bool(
            self.db.one("SELECT 1 FROM profiles WHERE mission_version_id = ?", (mission_version_id,))
        )
        blocking = [
            f
            for f in findings
            if f["status"] == FindingStatus.OPEN and Severity(f["severity"]) in BLOCKING_SEVERITIES
        ]
        pending = []
        for f in findings:
            act = f["proposed_action"]
            if f["status"] != FindingStatus.ACCEPTED:
                continue
            if act["kind"] == ActionKind.EXCLUDE_FEATURE and act["column"] not in c.excluded_features:
                pending.append({"finding_id": f["finding_id"], "change": f"exclude column {act['column']}"})
            elif act["kind"] == ActionKind.DEDUPLICATE_ROWS:
                pending.append({"finding_id": f["finding_id"], "change": "remove duplicate rows"})
            elif (
                act["kind"] == ActionKind.CHANGE_SPLIT_STRATEGY
                and c.validation.strategy != SplitStrategy.GROUP
            ):
                pending.append(
                    {"finding_id": f["finding_id"], "change": f"group the split by {c.entity_key}"}
                )
        active = self.active_run(mission_version_id)
        reasons = self._gate(mission_version_id, c)
        if not investigated:
            step = "investigate"
        elif blocking:
            step = "decide_findings"
        elif pending:
            step = "apply_changes"
        elif active:
            step = "wait_for_run"
        elif reasons:
            step = "review"
        else:
            step = "train"
        return {
            "mission_version_id": mission_version_id,
            "ready_to_train": not reasons and active is None,
            "reasons": reasons,
            "blocking": [
                {"finding_id": f["finding_id"], "check": f["check"], "what": f["explanation"]["what"]}
                for f in blocking
            ],
            "pending_changes": pending,
            "active_run": active,
            "next_step": step,
        }

    def holdout_prior_uses(self, run_id: str) -> list[str]:
        """Other runs whose final test already read the same holdout rows (same split assignment)."""
        row = self.db.one(
            """SELECT s.scope_hash FROM tasks t JOIN splits s ON s.id = json_extract(t.result_json, '$.split_id')
               WHERE t.run_id = ? AND t.name = 'split'""",
            (run_id,),
        )
        if row is None:
            return []
        others = self.db.all(
            """SELECT DISTINCT t.run_id FROM tasks t JOIN tasks ft ON ft.run_id = t.run_id AND ft.kind = 'final_test'
                 AND ft.state = 'succeeded'
               JOIN splits s ON s.id = json_extract(t.result_json, '$.split_id')
               WHERE t.name = 'split' AND s.scope_hash = ? AND t.run_id != ?""",
            (row["scope_hash"], run_id),
        )
        return [r["run_id"] for r in others]

    # ------------------------------------------------------------------ model and variable choice

    def latest_profile(self, mission_version_id: str) -> dict[str, Any]:
        row = self.db.one(
            "SELECT artifact_id FROM profiles WHERE mission_version_id = ? ORDER BY created_at DESC LIMIT 1",
            (mission_version_id,),
        )
        if row is None:
            raise CommandRejected("this mission version has not been investigated yet")
        return self.store.get_json(row["artifact_id"])

    def split_roles(self, mission_version_id: str):
        """Row roles for this mission version (train / validation / final test), known before any run."""
        from atlas.data_engine.splits import role_array

        cache = self.__dict__.setdefault("_roles_cache", {})
        if mission_version_id not in cache:
            c = self.contract(mission_version_id)
            cache[mission_version_id] = role_array(self.load_frame(c.dataset_version_id), c)
        return cache[mission_version_id]

    def train_mask(self, mission_version_id: str):
        from atlas.data_engine.splits import TRAIN

        roles = self.split_roles(mission_version_id)
        return None if roles is None else roles == TRAIN

    def sealed_roles(self, mission_version_id: str) -> tuple[int, ...]:
        """Outcomes stay hidden in row views until they have been used for their purpose:
        validation until a run is evaluated, the final test until a final test has run."""
        from atlas.data_engine.splits import HOLDOUT, VALIDATION

        runs = [
            r["id"]
            for r in self.db.all("SELECT id FROM runs WHERE mission_version_id = ?", (mission_version_id,))
        ]
        evaluated = any(self.evaluation(r) for r in runs)
        tested = any(self.final_evaluation(r) for r in runs)
        return tuple(x for x, done in ((VALIDATION, evaluated), (HOLDOUT, tested)) if not done)

    def split_preview(self, mission_version_id: str) -> dict[str, Any]:
        """The split this mission version will use, with every date window and gap, before training."""
        from atlas.data_engine.splits import SplitError, assign_roles, build_split

        c = self.contract(mission_version_id)
        dv = self.db.one("SELECT * FROM dataset_versions WHERE id = ?", (c.dataset_version_id,))
        df = self.load_frame(c.dataset_version_id)
        try:
            man = build_split(df, c, dv["content_hash"])["manifest"]
        except SplitError as exc:
            f = next((x for x in self.findings(mission_version_id) if x["check"] == "split_infeasible"), None)
            return {"ok": False, "error": str(exc), "repair": f["evidence"]["repair"] if f else None}
        _, folds = assign_roles(df, c)
        dates = parse_datetime(df[c.prediction_timestamp]).dt.normalize()
        fold_rows = []
        for k, fold in enumerate(folds):
            fd, sd = dates.iloc[fold["fit"]], dates.iloc[fold["score"]]
            gap = (
                (sd.min() - fd.max()).days
                if len(fd) and len(sd) and fd.notna().any() and sd.notna().any()
                else None
            )
            fold_rows.append(
                {
                    "fold": k,
                    "fit_rows": int(len(fold["fit"])),
                    "score_rows": int(len(fold["score"])),
                    "fit_dates": [_d(fd.min()), _d(fd.max())],
                    "score_dates": [_d(sd.min()), _d(sd.max())],
                    "gap_days": gap,
                    "labels_overlap": gap is not None
                    and c.validation.strategy == SplitStrategy.TEMPORAL
                    and gap < c.horizon_days,
                }
            )
        return {
            "ok": True,
            "strategy": man["strategy"],
            "horizon_days": c.horizon_days,
            "roles": man["roles"],
            "excluded_rows": man["excluded_rows"],
            "folds": fold_rows,
            "checks": man["checks"],
            "scope_hash": man["scope_hash"],
            "note": "Fold rows overlap by design (expanding window); a gap shorter than the horizon means a fold's "
            "training labels look into its scoring period."
            if c.validation.strategy == SplitStrategy.TEMPORAL
            else "",
        }

    def advise_models(self, mission_version_id: str) -> dict[str, Any]:
        from atlas.model_advice import advise

        c = self.contract(mission_version_id)
        out = advise(
            self.load_frame(c.dataset_version_id),
            self.latest_profile(mission_version_id),
            c,
            train_mask=self.train_mask(mission_version_id),
        )
        out["current"] = [m for m in c.model_families if m != "prior_baseline"]
        return out

    def variables(self, mission_version_id: str) -> dict[str, Any]:
        from atlas.feature_engine import plan_features

        c = self.contract(mission_version_id)
        plan = plan_features(c, self.latest_profile(mission_version_id))
        return {
            "used": [*plan.numeric, *plan.categorical],
            "numeric": plan.numeric,
            "categorical": plan.categorical,
            "derived": [d.model_dump() for d in plan.derived],
            "dropped": plan.dropped,
            "excluded": list(c.excluded_features),
            "engineer_date_features": c.engineer_date_features,
            "missing_flags": "every numeric and date variable gets a 0/1 missing flag when the training fold has gaps; "
            "categories get their own 'missing' level",
        }

    def revise(
        self,
        mission_version_id: str,
        *,
        actor: str,
        models: list[str] | None = None,
        drop: list[str] | None = None,
        keep: list[str] | None = None,
        date_features: bool | None = None,
    ) -> dict[str, Any]:
        """New mission version with the models and variables you chose, investigated and ready to run."""
        from atlas.model_advice import CANDIDATES, DEFAULT_SEARCH

        mv = self.mission_version(mission_version_id)
        c = MissionContract.model_validate(mv["contract"])
        changes: dict[str, Any] = {}
        notes: list[str] = []
        if models is not None:
            bad = [m for m in models if m not in CANDIDATES]
            if bad:
                raise CommandRejected(
                    f"unknown model type(s): {', '.join(bad)}; choose from {', '.join(CANDIDATES)}"
                )
            if not models:
                raise CommandRejected("pick at least one model besides the baseline")
            chosen = [m for m in CANDIDATES if m in models]
            search = {m: c.search.get(m) or DEFAULT_SEARCH[m] for m in chosen}
            n_trials = 1 + sum(
                int(np.prod([len(v) for v in sp.values()])) if sp else 1 for sp in search.values()
            )
            budget = c.budget.model_dump()
            budget["max_trials"] = max(budget["max_trials"], n_trials)
            changes.update(model_families=["prior_baseline", *chosen], search=search, budget=budget)
            notes.append(f"models: {', '.join(chosen)}")
        excluded = list(c.excluded_features)
        for col in drop or []:
            if col in (c.target, c.entity_key, c.prediction_timestamp):
                raise CommandRejected(
                    f"{col} is the target, ID or date column, so it is never a feature anyway"
                )
            if col not in excluded:
                excluded.append(col)
                notes.append(f"drop {col}")
        for col in keep or []:
            if col in excluded:
                excluded.remove(col)
                notes.append(f"keep {col}")
        if excluded != list(c.excluded_features):
            changes["excluded_features"] = excluded
        if date_features is not None and date_features != c.engineer_date_features:
            changes["engineer_date_features"] = date_features
            notes.append(f"date features {'on' if date_features else 'off'}")
        if not changes:
            raise CommandRejected("nothing changed")
        new = self.create_mission_version(
            mv["project_id"], c.with_changes(**changes), created_by=actor, reason="; ".join(notes)
        )
        self.investigate(new["id"])
        return new

    # ------------------------------------------------------------------ runs

    def _gate(self, mission_version_id: str, c: MissionContract) -> list[str]:
        reasons = []
        if not self.db.one("SELECT 1 FROM profiles WHERE mission_version_id = ?", (mission_version_id,)):
            reasons.append("this mission version has not been investigated")
        for f in self.findings(mission_version_id):
            act = f["proposed_action"]
            if f["status"] == FindingStatus.OPEN and Severity(f["severity"]) in BLOCKING_SEVERITIES:
                reasons.append(f"open {f['severity']} finding {f['finding_id']}: {f['summary']}")
            if (
                f["status"] == FindingStatus.ACCEPTED
                and act["kind"] == ActionKind.EXCLUDE_FEATURE
                and act["column"] not in c.excluded_features
            ):
                reasons.append(
                    f"finding {f['finding_id']} was accepted but {act['column']} is still a feature; create the new mission version"
                )
            if f["status"] == FindingStatus.ACCEPTED and act["kind"] == ActionKind.DEDUPLICATE_ROWS:
                reasons.append(
                    f"finding {f['finding_id']} was accepted but the duplicate rows are still in this version; create the new mission version"
                )
            if (
                f["status"] == FindingStatus.ACCEPTED
                and act["kind"] == ActionKind.CHANGE_SPLIT_STRATEGY
                and c.validation.strategy != SplitStrategy.GROUP
            ):
                reasons.append(
                    f"finding {f['finding_id']} was accepted but the split is still {c.validation.strategy}; create the new mission version"
                )
        if c.autonomy_mode == AutonomyMode.OBSERVER:
            reasons.append("observer mode does not execute jobs")
        return reasons

    def start_run(
        self,
        mission_version_id: str,
        *,
        actor: str,
        approve_plan: bool = False,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        if idempotency_key:
            prior = self.db.one("SELECT id FROM runs WHERE idempotency_key = ?", (idempotency_key,))
            if prior:
                return self.run_snapshot(prior["id"])
        mv = self.mission_version(mission_version_id)
        c = MissionContract.model_validate(mv["contract"])
        active = self.active_run(mission_version_id)
        if active:
            raise CommandRejected(
                f"run {active['id']} for this mission version is still {active['state']}; wait for it or cancel it first"
            )
        dv = self.db.one("SELECT * FROM dataset_versions WHERE id = ?", (c.dataset_version_id,))
        self.store.get_bytes(dv["source_artifact_id"])  # integrity check before anything is scheduled
        run_id = new_id("run")
        pid = mv["project_id"]
        with self.db.tx() as conn:
            conn.execute(
                """INSERT INTO runs(id, project_id, mission_version_id, state, budget_json, idempotency_key, created_at)
                   VALUES (?,?,?,?,?,?,?)""",
                (
                    run_id,
                    pid,
                    mission_version_id,
                    RunState.DRAFT.value,
                    dumps(c.budget.model_dump()),
                    idempotency_key,
                    utcnow(),
                ),
            )
            set_run_state(conn, run_id, RunState.INVESTIGATING)
        reasons = self._gate(mission_version_id, c)
        plan = build_experiment_plan(c)
        plan_reasons = validate_plan(plan, c, self.settings)
        with self.db.tx() as conn:
            plan_id = new_id("plan")
            conn.execute(
                "INSERT INTO plans(id, run_id, version, config_json, config_hash, status, proposed_by, created_at) VALUES (?,?,?,?,?,?,?,?)",
                (
                    plan_id,
                    run_id,
                    1,
                    dumps(plan.model_dump(mode="json")),
                    plan.content_hash(),
                    "rejected" if plan_reasons else "proposed",
                    plan.proposed_by,
                    utcnow(),
                ),
            )
            conn.execute("UPDATE runs SET plan_id = ? WHERE id = ?", (plan_id, run_id))
            emit(
                conn,
                project_id=pid,
                run_id=run_id,
                kind=EventKind.PLAN_PROPOSED,
                source="coordinator",
                payload={"plan_id": plan_id, "task_count": len(plan.tasks), "trial_count": len(plan.trials)},
            )
            if plan_reasons:
                emit(
                    conn,
                    project_id=pid,
                    run_id=run_id,
                    kind=EventKind.PLAN_REJECTED,
                    source="policy",
                    payload={"plan_id": plan_id, "reasons": plan_reasons},
                )
            if reasons or plan_reasons:
                set_run_state(conn, run_id, RunState.BLOCKED, outcome="blocked")
                emit(
                    conn,
                    project_id=pid,
                    run_id=run_id,
                    kind=EventKind.RUN_BLOCKED,
                    source="policy",
                    payload={"reasons": reasons + plan_reasons},
                )
            else:
                set_run_state(conn, run_id, RunState.REVIEW)
        auto = c.autonomy_mode == AutonomyMode.MISSION
        if not (reasons or plan_reasons) and (approve_plan or auto):
            self.approve_plan(run_id, actor=actor if approve_plan else "policy:mission_mode")
        return self.run_snapshot(run_id)

    def approve_plan(self, run_id: str, *, actor: str) -> None:
        run = self.db.one("SELECT * FROM runs WHERE id = ?", (run_id,))
        if run is None:
            raise KeyError(run_id)
        if RunState(run["state"]) != RunState.REVIEW:
            raise CommandRejected(f"run is {run['state']}; only a run in review can have its plan approved")
        plan_row = self.db.one("SELECT * FROM plans WHERE id = ?", (run["plan_id"],))
        plan = Plan.model_validate_json(plan_row["config_json"])
        c = self.contract(run["mission_version_id"])
        again = validate_plan(plan, c, self.settings)  # re-check at execution time
        if again:
            raise CommandRejected(again)
        with self.db.tx() as conn:
            conn.execute(
                "UPDATE plans SET status = 'approved' WHERE id = ? AND status = 'proposed'", (plan_row["id"],)
            )
            conn.execute(
                """INSERT INTO decisions(id, project_id, run_id, actor, action, scope_json, evidence_ids_json, policy_outcome,
                                         rationale, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    new_id("dec"),
                    run["project_id"],
                    run_id,
                    actor,
                    "plan.approve",
                    dumps({"plan_hash": plan_row["config_hash"]}),
                    "[]",
                    "allowed",
                    f"approved {len(plan.trials)} trials within budget",
                    utcnow(),
                ),
            )
            emit(
                conn,
                project_id=run["project_id"],
                run_id=run_id,
                kind=EventKind.PLAN_APPROVED,
                source="user",
                payload={"plan_id": plan_row["id"], "reasons": []},
            )
            self._insert_tasks(conn, run_id, plan_row["id"], plan.tasks, c.budget.max_task_attempts)
            set_run_state(conn, run_id, RunState.RUNNING)

    def _insert_tasks(
        self, conn, run_id: str, plan_id: str, tasks: list[PlannedTask], max_attempts: int
    ) -> None:
        project_id = conn.execute("SELECT project_id FROM runs WHERE id = ?", (run_id,)).fetchone()[0]
        for t in tasks:
            tid = new_id("task")
            conn.execute(
                """INSERT INTO tasks(id, run_id, plan_id, kind, name, spec_json, deps_json, state, attempt, max_attempts,
                                     created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    tid,
                    run_id,
                    plan_id,
                    t.kind.value,
                    t.name,
                    dumps(t.spec),
                    dumps([d.model_dump() for d in t.deps]),
                    TaskState.QUEUED.value,
                    0,
                    max_attempts,
                    utcnow(),
                    utcnow(),
                ),
            )
            emit(
                conn,
                project_id=project_id,
                run_id=run_id,
                kind=EventKind.TASK_QUEUED,
                source="coordinator",
                correlation_id=tid,
                payload={"task_id": tid, "kind": t.kind.value, "attempt": 0},
            )

    def cancel_run(self, run_id: str, *, actor: str) -> dict[str, Any]:
        changed = self.queue.cancel_run(run_id)
        if changed:
            run = self.db.one("SELECT project_id FROM runs WHERE id = ?", (run_id,))
            with self.db.tx() as conn:
                conn.execute(
                    """INSERT INTO decisions(id, project_id, run_id, actor, action, scope_json, evidence_ids_json, policy_outcome,
                                             rationale, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (
                        new_id("dec"),
                        run["project_id"],
                        run_id,
                        actor,
                        "run.cancel",
                        dumps({"run_id": run_id}),
                        "[]",
                        "allowed",
                        "cancel requested",
                        utcnow(),
                    ),
                )
        return self.run_snapshot(run_id)

    def run_snapshot(self, run_id: str) -> dict[str, Any]:
        run = self.db.one("SELECT * FROM runs WHERE id = ?", (run_id,))
        if run is None:
            raise KeyError(run_id)
        tasks = self.db.all(
            "SELECT id, name, kind, state, attempt, max_attempts, error, deps_json, result_json, updated_at FROM tasks WHERE run_id = ? ORDER BY created_at, name",
            (run_id,),
        )
        trials = self.db.all("SELECT * FROM trials WHERE run_id = ? ORDER BY created_at", (run_id,))
        blocked = self.db.one(
            "SELECT payload_json FROM events WHERE run_id = ? AND kind = 'run.blocked' ORDER BY sequence DESC LIMIT 1",
            (run_id,),
        )
        lock = self.db.one("SELECT * FROM selection_locks WHERE run_id = ?", (run_id,))
        return {
            "run": dict(run),
            "tasks": [
                {
                    **dict(t),
                    "deps": json.loads(t["deps_json"]),
                    "result": json.loads(t["result_json"]) if t["result_json"] else None,
                }
                for t in tasks
            ],
            "trials": [{**dict(t), "params": json.loads(t["params_json"])} for t in trials],
            "blocked_reasons": json.loads(blocked["payload_json"])["reasons"] if blocked else [],
            "selection_lock": dict(lock) if lock else None,
            "evaluation": self.evaluation(run_id),
            "final_evaluation": self.final_evaluation(run_id),
            "holdout_prior_uses": self.holdout_prior_uses(run_id),
        }

    def evaluation(self, run_id: str) -> dict[str, Any] | None:
        row = self.db.one(
            "SELECT id FROM artifacts WHERE run_id = ? AND type = 'evaluation' ORDER BY created_at DESC LIMIT 1",
            (run_id,),
        )
        return self.store.get_json(row["id"]) if row else None

    def final_evaluation(self, run_id: str) -> dict[str, Any] | None:
        row = self.db.one(
            "SELECT id FROM artifacts WHERE run_id = ? AND type = 'final_evaluation' ORDER BY created_at DESC LIMIT 1",
            (run_id,),
        )
        return self.store.get_json(row["id"]) if row else None

    def trial_metrics(self, trial_id: str) -> list[dict[str, Any]]:
        return [
            dict(r)
            for r in self.db.all(
                "SELECT * FROM metrics WHERE trial_id = ? ORDER BY scope, fold, name", (trial_id,)
            )
        ]

    # ------------------------------------------------------------------ selection and final test

    def lock_selection(
        self, run_id: str, *, actor: str, trial_id: str | None = None, rationale: str = ""
    ) -> dict[str, Any]:
        run = self.db.one("SELECT * FROM runs WHERE id = ?", (run_id,))
        if run is None:
            raise KeyError(run_id)
        if RunState(run["state"]) != RunState.EVALUATING:
            raise CommandRejected(f"run is {run['state']}; selection can be locked only after evaluation")
        ev = self.evaluation(run_id)
        if ev is None:
            raise CommandRejected("no evaluation recorded for this run")
        chosen = trial_id or ev["recommended_trial_id"]
        if chosen is None:
            raise CommandRejected(
                "no candidate demonstrated sufficient improvement; to lock one anyway name it explicitly with a rationale"
            )
        if trial_id and trial_id != ev["recommended_trial_id"] and len(rationale.strip()) < 10:
            raise CommandRejected("overriding the recommendation needs a written rationale")
        board = {r["trial_id"]: r for r in ev["leaderboard"]}
        if chosen not in board or chosen == ev["baseline_trial_id"]:
            raise CommandRejected(f"{chosen} is not an eligible candidate in this run's evaluation")
        cand = self.db.one("SELECT * FROM trials WHERE id = ?", (chosen,))
        base = self.db.one("SELECT * FROM trials WHERE id = ?", (ev["baseline_trial_id"],))
        manifest = self.store.get_json(cand["manifest_artifact_id"])
        c = self.contract(run["mission_version_id"])
        protocol = {
            "candidate": {
                "trial_id": cand["id"],
                "adapter": cand["adapter"],
                "params": json.loads(cand["params_json"]),
                "seed": cand["seed"],
            },
            "baseline": {
                "trial_id": base["id"],
                "adapter": base["adapter"],
                "params": json.loads(base["params_json"]),
                "seed": base["seed"],
            },
            "split_id": cand["split_id"],
            "feature_plan": manifest["feature_plan"],
            "feature_plan_hash": manifest["feature_plan_hash"],
            "refit_on": "train+validation",
            "primary_metric": c.metric.name,
            "metrics": ["average_precision", "roc_auc", "log_loss", "brier"],
            "threshold_policy": "none: ranking evaluation; an operating threshold is chosen in a later phase on validation data",
            "evaluation_artifact": self.db.one(
                "SELECT id FROM artifacts WHERE run_id = ? AND type = 'evaluation' ORDER BY created_at DESC LIMIT 1",
                (run_id,),
            )["id"],
        }
        prior_uses = self.holdout_prior_uses(run_id)
        protocol["holdout_previously_used_by"] = prior_uses
        protocol_hash = hashlib.sha256(dumps(protocol).encode()).hexdigest()
        lock_id = new_id("lock")
        with self.db.tx() as conn:
            conn.execute(
                """INSERT INTO selection_locks(id, run_id, trial_id, protocol_json, protocol_hash, actor, created_at)
                   VALUES (?,?,?,?,?,?,?)""",
                (lock_id, run_id, chosen, dumps(protocol), protocol_hash, actor, utcnow()),
            )
            conn.execute(
                """INSERT INTO decisions(id, project_id, run_id, actor, action, scope_json, evidence_ids_json, policy_outcome,
                                         rationale, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    new_id("dec"),
                    run["project_id"],
                    run_id,
                    actor,
                    "selection.lock",
                    dumps(
                        {
                            "protocol_hash": protocol_hash,
                            "chosen_trial_id": chosen,
                            "recommended_trial_id": ev["recommended_trial_id"],
                            "override": chosen != ev["recommended_trial_id"],
                            "metric": c.metric.name,
                            "holdout_previously_used_by": prior_uses,
                        }
                    ),
                    dumps([protocol["evaluation_artifact"]]),
                    "allowed",
                    rationale or "; ".join(ev["reasons"]),
                    utcnow(),
                ),
            )
            emit(
                conn,
                project_id=run["project_id"],
                run_id=run_id,
                kind=EventKind.SELECTION_LOCKED,
                source="user",
                payload={"lock_id": lock_id, "trial_id": chosen, "protocol_hash": protocol_hash},
            )
            self._insert_tasks(
                conn,
                run_id,
                run["plan_id"],
                [
                    PlannedTask(
                        name="final_test", kind=TaskKind.FINAL_TEST, deps=[Dependency(task="evaluate")]
                    )
                ],
                c.budget.max_task_attempts,
            )
            set_run_state(conn, run_id, RunState.FINAL_TEST)
        return {"lock_id": lock_id, "protocol": protocol, "protocol_hash": protocol_hash}

    # ------------------------------------------------------------------ reproduction

    def reproduce(self, trial_id: str, *, actor: str) -> str:
        trial = self.db.one("SELECT * FROM trials WHERE id = ?", (trial_id,))
        if trial is None or trial["manifest_artifact_id"] is None:
            raise CommandRejected(f"{trial_id} is not a reproducible trial")
        src_run = self.db.one("SELECT * FROM runs WHERE id = ?", (trial["run_id"],))
        c = self.contract(src_run["mission_version_id"])
        plan = Plan(
            purpose="reproduction",
            mission_version=c.version,
            proposed_by=f"reproduce:{trial_id}",
            tasks=[
                PlannedTask(name="split", kind=TaskKind.SPLIT),
                PlannedTask(
                    name="trial_reproduction",
                    kind=TaskKind.TRIAL,
                    spec={
                        "adapter": trial["adapter"],
                        "params": json.loads(trial["params_json"]),
                        "seed": trial["seed"],
                        "reproduces_trial_id": trial_id,
                    },
                    deps=[Dependency(task="split")],
                ),
            ],
        )
        reasons = validate_plan(plan, c, self.settings)
        if reasons:
            raise CommandRejected(reasons)
        run_id = new_id("run")
        pid = src_run["project_id"]
        with self.db.tx() as conn:
            conn.execute(
                """INSERT INTO runs(id, project_id, mission_version_id, state, budget_json, created_at) VALUES (?,?,?,?,?,?)""",
                (
                    run_id,
                    pid,
                    src_run["mission_version_id"],
                    RunState.DRAFT.value,
                    dumps(c.budget.model_dump()),
                    utcnow(),
                ),
            )
            plan_id = new_id("plan")
            conn.execute(
                "INSERT INTO plans(id, run_id, version, config_json, config_hash, status, proposed_by, created_at) VALUES (?,?,?,?,?,?,?,?)",
                (
                    plan_id,
                    run_id,
                    1,
                    dumps(plan.model_dump(mode="json")),
                    plan.content_hash(),
                    "approved",
                    plan.proposed_by,
                    utcnow(),
                ),
            )
            conn.execute("UPDATE runs SET plan_id = ? WHERE id = ?", (plan_id, run_id))
            for s in (RunState.INVESTIGATING, RunState.REVIEW):
                set_run_state(conn, run_id, s)
            emit(
                conn,
                project_id=pid,
                run_id=run_id,
                kind=EventKind.PLAN_APPROVED,
                source="user",
                payload={"plan_id": plan_id, "reasons": [f"reproduction of {trial_id} requested by {actor}"]},
            )
            self._insert_tasks(conn, run_id, plan_id, plan.tasks, c.budget.max_task_attempts)
            set_run_state(conn, run_id, RunState.RUNNING)
        return run_id

    def reproduction_result(self, run_id: str) -> dict[str, Any]:
        new = self.db.one(
            "SELECT * FROM trials WHERE run_id = ? AND reproduces_trial_id IS NOT NULL", (run_id,)
        )
        if new is None:
            raise CommandRejected("the reproduction trial has not completed")
        existing = self.db.one(
            "SELECT id FROM artifacts WHERE run_id = ? AND type = 'reproduction_report'", (run_id,)
        )
        if existing:
            return self.store.get_json(existing["id"])
        orig = self.db.one("SELECT * FROM trials WHERE id = ?", (new["reproduces_trial_id"],))
        report = compare_manifests(
            self.store.get_json(orig["manifest_artifact_id"]),
            self.store.get_json(new["manifest_artifact_id"]),
        )
        report.update({"source_trial_id": orig["id"], "new_trial_id": new["id"]})
        pid = self.db.one("SELECT project_id FROM runs WHERE id = ?", (run_id,))["project_id"]
        with self.db.tx() as conn:
            self.store.put_json(
                conn,
                report,
                project_id=pid,
                run_id=run_id,
                type="reproduction_report",
                sensitivity=Sensitivity.AGGREGATE,
                parents=[(orig["manifest_artifact_id"], "original"), (new["manifest_artifact_id"], "rerun")],
            )
            emit(
                conn,
                project_id=pid,
                run_id=run_id,
                kind=EventKind.REPRODUCTION_COMPLETED,
                source="evidence",
                payload={
                    "source_trial_id": orig["id"],
                    "new_trial_id": new["id"],
                    "matched": report["matched"],
                },
            )
        return report


__all__ = ["Atlas", "CommandRejected", "IngestionError"]
