"""The command center workbench: data viewer, explained findings, model advice and choice, variables, and
weights, through the HTTP API, plus the invariants the new engine pieces must keep."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from atlas.contracts import MissionContract
from atlas.evaluation.weights import model_weights
from atlas.explain import _TEXT, explain
from atlas.feature_engine import FeaturePlan, build_preprocessor, days_before_prediction, plan_features
from tests.conftest import TEMPLATE, make_settings


@pytest.fixture
def client(tmp_path, monkeypatch):
    s = make_settings(tmp_path)
    monkeypatch.setenv("ATLAS_DB_PATH", str(s.db_path))
    monkeypatch.setenv("ATLAS_ARTIFACT_ROOT", str(s.artifact_root))
    monkeypatch.setenv("ATLAS_DATA_ROOT", str(s.data_root))
    monkeypatch.setenv("ATLAS_ENV", "test")  # never spawn worker processes from tests
    from apps.api import main
    from atlas import config

    for f in (main.atlas, main._frame, main._columns, config.get_settings):
        f.cache_clear()
    with TestClient(main.app) as c:
        yield c
    for f in (main.atlas, main._frame, main._columns, config.get_settings):
        f.cache_clear()


def _mission(client, small_csv, **changes) -> tuple[str, str, str]:
    pid = client.post("/api/v1/projects", json={"name": "wb"}).json()["id"]
    ds = client.post(
        "/api/v1/datasets", data={"project_id": pid}, files={"file": ("churn.csv", small_csv, "text/csv")}
    ).json()["id"]
    contract = json.loads(json.dumps(TEMPLATE))
    contract.update(dataset_version_id=ds, **changes)
    mv = client.post("/api/v1/missions", json={"project_id": pid, "contract": contract}).json()["id"]
    client.post(f"/api/v1/missions/{mv}/investigate", json={})
    return pid, ds, mv


def test_rows_columns_and_row_switch(client, small_csv, small_data, monkeypatch):
    _, ds, mv = _mission(client, small_csv)
    df = small_data[0]
    page = client.get(
        f"/api/v1/datasets/{ds}/rows", params={"limit": 5, "sort": "tenure_months", "desc": True}
    ).json()
    assert page["total"] == len(df) and len(page["rows"]) == 5
    col = page["columns"].index("tenure_months")
    assert page["rows"][0][col] == df["tenure_months"].max()
    hit = client.get(
        f"/api/v1/datasets/{ds}/rows", params={"q": "two_year", "column": "contract_type"}
    ).json()
    assert hit["total"] == int((df["contract_type"] == "two_year").sum())

    cols = client.get(f"/api/v1/datasets/{ds}/columns", params={"mission_version_id": mv}).json()
    from atlas.data_engine.splits import TRAIN, role_array

    train = role_array(df, MissionContract.model_validate({**TEMPLATE, "dataset_version_id": ds})) == TRAIN
    assert cols["rate_scope"] == "training rows only"
    assert cols["base_rate"] == pytest.approx(df["churn_30d"][train].mean())
    ct = next(c for c in cols["columns"] if c["name"] == "contract_type")
    for b in ct["bars"]:
        every = df["contract_type"] == b["label"]
        assert b["count"] == int(every.sum())  # counts use every row; outcome rates use training rows
        assert b["rate"] == pytest.approx(df["churn_30d"][every & train].mean())
        assert b["labelled"] == int((every & train).sum())
    roles = {c["name"]: c["role"] for c in cols["columns"]}
    assert roles["churn_30d"] == "target" and roles["subscriber_id"] == "id"

    from apps.api import main
    from atlas import config

    monkeypatch.setenv("ATLAS_SHOW_ROWS", "false")
    main.atlas.cache_clear()
    config.get_settings.cache_clear()
    assert client.get(f"/api/v1/datasets/{ds}/rows").status_code == 403


def test_findings_are_explained(client, small_csv):
    _, _, mv = _mission(client, small_csv)
    fs = client.get(f"/api/v1/missions/{mv}/findings").json()
    assert fs and all(f["explanation"]["what"] and f["explanation"]["why"] for f in fs)
    crit = next(f for f in fs if f["check"] == "post_outcome_feature")
    assert crit["explanation"]["blocks_training"] is True
    assert crit["affected_columns"][0] in crit["explanation"]["what"]


def test_every_check_has_its_own_explanation():
    import re
    from pathlib import Path

    src = Path("atlas/data_engine/investigate.py").read_text()
    checks = set(re.findall(r'check="([a-z_]+)"', src))
    assert checks <= set(_TEXT), f"unexplained checks: {checks - set(_TEXT)}"
    e = explain({"check": "nope", "severity": "info", "affected_columns": [], "summary": "s"})
    assert e["what"]


def test_pick_models_train_compare_and_weights(client, small_csv):
    _, _, mv = _mission(client, small_csv)
    adv = client.get(f"/api/v1/missions/{mv}/advice").json()
    assert {m["model"] for m in adv["models"]} == {"logistic", "random_forest", "gradient_boosting"}
    assert adv["current"] == ["logistic"] and "logistic" in adv["recommended"]

    # blocking findings must be decided before training, through the same endpoints the page uses
    r = client.post(f"/api/v1/missions/{mv}/train", json={})
    assert r.status_code == 409
    for f in client.get(f"/api/v1/missions/{mv}/findings").json():
        if f["status"] == "open" and f["proposed_action"]["kind"] in ("exclude_feature", "deduplicate_rows"):
            client.post(
                f"/api/v1/findings/{f['finding_id']}/disposition",
                json={"status": "accepted", "actor": "user:t", "rationale": "apply it"},
            )
        elif f["status"] == "open" and f["severity"] in ("high", "critical"):
            client.post(
                f"/api/v1/findings/{f['finding_id']}/disposition",
                json={"status": "justified", "actor": "user:t", "rationale": "known"},
            )
    mv2 = client.post(f"/api/v1/missions/{mv}/versions", json={}).json()["id"]
    client.post(f"/api/v1/missions/{mv2}/investigate", json={})

    bad = client.post(f"/api/v1/missions/{mv2}/revise", json={"models": ["xgboost"]})
    assert bad.status_code == 409
    mv3 = client.post(
        f"/api/v1/missions/{mv2}/revise", json={"models": ["logistic", "gradient_boosting"]}
    ).json()
    assert mv3["contract"]["model_families"] == ["prior_baseline", "logistic", "gradient_boosting"]
    assert client.get(f"/api/v1/missions/{mv3['id']}/variables").json()["used"]

    out = client.post(f"/api/v1/missions/{mv3['id']}/train", json={})
    assert out.status_code == 201 and out.json()["worker_started"] is False
    run_id = out.json()["run"]["id"]
    from apps.api import main
    from atlas.experiment_engine.worker import Worker

    Worker(main.atlas(), worker_id="t").run_until_idle(run_id)

    w = client.get(f"/api/v1/runs/{run_id}/weights").json()
    models = {m["model"]: m for m in w["models"]}
    assert set(models) == {"logistic", "gradient_boosting"}
    assert models["logistic"]["weights"]["coefficients"]["features"]
    assert models["gradient_boosting"]["weights"]["permutation"]["variables"]
    mc = w["model_choice"]
    assert {t["model"] for t in mc["types"]} == {"logistic", "gradient_boosting"}
    others = [t for t in mc["types"] if t["verdict"] != "best on validation"]
    assert others and others[0]["best_minus_this"]["ci_low"] is not None
    assert mc["summary"]


def test_centred_category_weights_predict_exactly_like_the_model():
    rng = np.random.default_rng(0)
    n = 1500
    df = pd.DataFrame({"x": rng.normal(size=n), "c": rng.choice(["a", "b", "c"], n)})
    y = ((df.x + (df.c == "b") * 1.5 + rng.normal(size=n)) > 1).astype(int).to_numpy()
    plan = FeaturePlan(mission_version=1, numeric=["x"], categorical=["c"], dropped={}, transforms=[])
    pipe = Pipeline([("features", build_preprocessor(plan)), ("model", LogisticRegression())]).fit(df, y)
    w = model_weights(pipe, "logistic", plan, df, y, "average_precision", 0)
    feats = {f["feature"]: f["weight"] for f in w["coefficients"]["features"]}
    z = pipe.named_steps["features"].transform(df)
    names = pipe.named_steps["features"].get_feature_names_out()
    logit = w["coefficients"]["intercept"] + z @ np.array([feats[n] for n in names])
    assert np.allclose(1 / (1 + np.exp(-logit)), pipe.predict_proba(df)[:, 1])
    assert feats["categorical__c_b"] > 0 > feats["categorical__c_a"]
    assert sum(feats[k] for k in feats if k.startswith("categorical__")) == pytest.approx(0, abs=1e-9)


def test_date_features_mask_the_future_and_leave_old_plans_unchanged(small_data):
    x = pd.DataFrame(
        {"as_of": ["2025-03-01", "2025-03-01", "2025-03-01"], "d": ["2025-02-20", "2025-03-05", None]}
    )
    out = days_before_prediction(x)
    assert out[0, 0] == 9 and np.isnan(out[1, 0]) and np.isnan(out[2, 0])

    from atlas.data_engine.profile import profile_frame

    df = small_data[0]
    c = MissionContract.model_validate({**TEMPLATE, "dataset_version_id": "dsv_x"})
    profile = profile_frame(
        df, target=c.target, entity_key=c.entity_key, prediction_timestamp=c.prediction_timestamp
    )
    off = plan_features(c, profile)
    on = plan_features(c.model_copy(update={"engineer_date_features": True}), profile)
    assert not off.derived and on.derived
    assert off.content_hash() != on.content_hash()
    # a plan without derived features hashes as it did before derived features existed (1.0.0 engine)
    data = off.model_dump(mode="json")
    data.pop("derived"), data.pop("prediction_timestamp")
    data["engine_version"] = "1.0.0"
    import hashlib

    from atlas.metadata import dumps

    assert off.content_hash() == hashlib.sha256(dumps(data).encode()).hexdigest()


def test_report_names_the_users_file_not_synthetic_data(tmp_path):
    from atlas.data_engine.synthetic import generate
    from atlas.evidence.report import run_report
    from atlas.experiment_engine.worker import Worker
    from atlas.service import Atlas
    from tests.conftest import SMALL, make_settings

    a = Atlas(make_settings(tmp_path), n_resamples=40)
    df = generate(SMALL)[0].drop(columns=["termination_date", "save_desk_contact_30d", "record_id"])
    pid = a.ensure_project("mine")
    dv = a.ingest(pid, "my_customers.csv", df.drop_duplicates().to_csv(index=False).encode())
    mv = a.create_mission_version(
        pid, {**TEMPLATE, "dataset_version_id": dv["id"]}, created_by="u", reason="t"
    )
    a.investigate(mv["id"])
    run = a.start_run(mv["id"], actor="u", approve_plan=True)["run"]["id"]
    Worker(a, worker_id="t").run_until_idle(run)
    text = run_report(a, run)
    assert "your file my_customers.csv" in text and "synthetic" not in text.lower()
