"""API behavior and the boundaries it must hold: localhost-only settings, no row-level artifact
downloads, strict request schemas, structured errors, and SSE replay from a cursor."""

import json

import pytest
from fastapi.testclient import TestClient

from atlas.data_engine.synthetic import DATA_DICTIONARY
from tests.conftest import TEMPLATE, make_settings


@pytest.fixture
def client(tmp_path, monkeypatch):
    s = make_settings(tmp_path)
    monkeypatch.setenv("ATLAS_DB_PATH", str(s.db_path))
    monkeypatch.setenv("ATLAS_ARTIFACT_ROOT", str(s.artifact_root))
    monkeypatch.setenv("ATLAS_DATA_ROOT", str(s.data_root))
    from apps.api import main

    main.atlas.cache_clear()
    from atlas import config

    config.get_settings.cache_clear()
    with TestClient(main.app) as c:
        yield c
    main.atlas.cache_clear()
    config.get_settings.cache_clear()


def _project(client) -> str:
    return client.post("/api/v1/projects", json={"name": "api"}).json()["id"]


def test_page_and_health(client):
    assert client.get("/").status_code == 200
    assert client.get("/api/v1/health").json()["status"] == "healthy"


def test_upload_profile_findings_and_blocked_run(client, small_csv):
    pid = _project(client)
    r = client.post(
        "/api/v1/datasets", data={"project_id": pid}, files={"file": ("churn.csv", small_csv, "text/csv")}
    )
    assert r.status_code == 201, r.text
    dv = r.json()
    contract = {**TEMPLATE, "dataset_version_id": dv["id"]}
    mv = client.post("/api/v1/missions", json={"project_id": pid, "contract": contract}).json()
    inv = client.post(f"/api/v1/missions/{mv['id']}/investigate").json()
    checks = {f["check"] for f in inv["findings"]}
    assert {"post_outcome_feature", "target_proxy"} <= checks
    assert client.get(f"/api/v1/missions/{mv['id']}/profile").json()["scope"] == "full"
    run = client.post("/api/v1/runs", json={"mission_version_id": mv["id"], "approve_plan": True}).json()
    assert run["run"]["state"] == "blocked" and run["blocked_reasons"]

    raw = client.get(f"/api/v1/datasets/{dv['id']}").json()["source_artifact_id"]
    assert (
        client.get(f"/api/v1/artifacts/{raw}/content").status_code == 403
    )  # raw rows never leave through the API
    assert client.get(f"/api/v1/artifacts/{raw}").json()["sensitivity"] == "local_only"

    events = client.get(f"/api/v1/projects/{pid}/events", params={"once": True}).text
    seqs = [int(line[4:]) for line in events.splitlines() if line.startswith("id: ")]
    assert seqs == sorted(seqs) and seqs[0] == 1
    tail = client.get(
        f"/api/v1/projects/{pid}/events", params={"once": True}, headers={"Last-Event-ID": str(seqs[-3])}
    ).text
    assert [int(x[4:]) for x in tail.splitlines() if x.startswith("id: ")] == seqs[-2:]


def test_structured_errors(client):
    pid = _project(client)
    bad = client.post(
        "/api/v1/datasets",
        data={"project_id": pid},
        files={"file": ("../../etc/passwd.csv", b"a\n1\n", "text/csv")},
    )
    assert bad.status_code == 422 and bad.json()["error"] == "unsafe_filename"
    assert client.get("/api/v1/runs/run_missing").status_code == 404
    r = client.post(
        "/api/v1/missions",
        json={"project_id": pid, "contract": {**TEMPLATE, "dataset_version_id": "dsv_nope"}},
    )
    assert r.status_code == 409
    extra = client.post(
        "/api/v1/findings/fnd_x/disposition",
        json={"status": "accepted", "actor": "u", "rationale": "ok!", "force": True},
    )
    assert extra.status_code == 422


def test_data_dictionary_marks_post_outcome_columns():
    assert "AFTER" in DATA_DICTIONARY["save_desk_contact_30d"]
    assert "Post-outcome" in DATA_DICTIONARY["termination_date"]


def test_template_is_a_valid_contract():
    from atlas.contracts import MissionContract

    MissionContract.model_validate({**json.loads(json.dumps(TEMPLATE)), "dataset_version_id": "dsv_x"})
