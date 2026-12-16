from __future__ import annotations

import json
from pathlib import Path

import pytest

from atlas.config import Settings
from atlas.contracts import Disposition, FindingStatus
from atlas.data_engine.synthetic import SyntheticConfig, generate
from atlas.experiment_engine.worker import Worker
from atlas.service import Atlas

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = json.loads((ROOT / "config" / "missions" / "telecom_churn_30d.json").read_text())
SMALL = SyntheticConfig(
    seed=3, n_subscribers=700, n_months=10, monthly_new_subscribers=30, future_payment_rows=8
)
ACTOR = "user:test"


def make_settings(root: Path, **kw) -> Settings:
    return Settings(
        env="test",
        db_path=root / "atlas.db",
        artifact_root=root / "artifacts",
        data_root=root / "data",
        **kw,
    )


def contract_for(dataset_version_id: str, **changes) -> dict:
    c = json.loads(json.dumps(TEMPLATE))
    c["dataset_version_id"] = dataset_version_id
    for k, v in changes.items():
        c[k] = v
    return c


@pytest.fixture(scope="session")
def small_data():
    df, manifest = generate(SMALL)
    return df, manifest


@pytest.fixture(scope="session")
def small_csv(small_data) -> bytes:
    return small_data[0].to_csv(index=False, lineterminator="\n").encode()


@pytest.fixture
def atlas(tmp_path) -> Atlas:
    return Atlas(make_settings(tmp_path), n_resamples=40)


def ingest_and_mission(a: Atlas, csv: bytes, **changes) -> tuple[str, dict, dict]:
    pid = a.ensure_project("test")
    dv = a.ingest(pid, "churn.csv", csv, source_type="synthetic")
    mv = a.create_mission_version(pid, contract_for(dv["id"], **changes), created_by=ACTOR, reason="test")
    return pid, dv, mv


def resolve_recommended(a: Atlas, mission_version_id: str) -> dict:
    """Accept the four planted-trap findings, justify the timestamp one, apply, re-investigate."""
    for f in a.findings(mission_version_id):
        if f["status"] != FindingStatus.OPEN:
            continue
        if f["check"] in {
            "post_outcome_feature",
            "target_proxy",
            "identifier_as_feature",
            "exact_duplicate_rows",
        }:
            a.disposition(
                f["finding_id"],
                Disposition(status="accepted", actor=ACTOR, rationale="recommended treatment"),
            )
        elif f["check"] == "timestamp_after_prediction_time":
            a.disposition(
                f["finding_id"],
                Disposition(status="justified", actor=ACTOR, rationale="raw datetime is not a feature"),
            )
    mv2 = a.apply_accepted_findings(mission_version_id, actor=ACTOR)
    a.investigate(mv2["id"])
    return mv2


def prepared_mission(a: Atlas, csv: bytes, **changes) -> dict:
    _, _, mv = ingest_and_mission(a, csv, **changes)
    a.investigate(mv["id"])
    return resolve_recommended(a, mv["id"])


@pytest.fixture(scope="session")
def completed(tmp_path_factory, small_csv):
    """One full slice: evaluation, locked holdout, reproduction. Shared by read-only tests."""
    root = tmp_path_factory.mktemp("slice")
    a = Atlas(make_settings(root), n_resamples=40)
    mv2 = prepared_mission(a, small_csv)
    snap = a.start_run(mv2["id"], actor=ACTOR, approve_plan=True)
    run_id = snap["run"]["id"]
    w = Worker(a, "w-test")
    w.run_until_idle(run_id)
    evaluated = a.run_snapshot(run_id)
    lock = a.lock_selection(run_id, actor=ACTOR)
    w.run_until_idle(run_id)
    repro_run = a.reproduce(evaluated["evaluation"]["recommended_trial_id"], actor=ACTOR)
    w.run_until_idle(repro_run)
    return {
        "atlas": a,
        "mv2": mv2,
        "run_id": run_id,
        "evaluated": evaluated,
        "lock": lock,
        "final": a.run_snapshot(run_id),
        "repro_run": repro_run,
        "repro": a.reproduction_result(repro_run),
    }
