import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from atlas.planner import ClaudePlanner, TemplatePlanner
from atlas.spec import PlanRejected, TaskSpec, validate_plan
from tests.conftest import make_spec


# ---------------------------------------------------------------- contract
def test_spec_rejects_unknown_tools_and_ungated_exports():
    with pytest.raises(ValidationError):
        make_spec(allowed_tools=["sql_read", "launch_missiles"])
    with pytest.raises(ValidationError):
        make_spec(approval_required_for=[])
    with pytest.raises(ValidationError):
        make_spec(target_zips=["8090"])


def test_plan_validation_blocks_bypasses():
    spec = make_spec()
    with pytest.raises(PlanRejected):
        validate_plan(spec, [TaskSpec(name="a", tool="sql_read"), TaskSpec(name="b", tool="commit_export", depends_on=["a"])])
    with pytest.raises(PlanRejected):
        validate_plan(spec, [TaskSpec(name="a", tool="sql_read", depends_on=["later"])])
    narrow = make_spec(allowed_tools=["sql_read", "serviceability_api", "rules_engine", "propensity_score", "verifier"], approval_required_for=["commit_export"])
    with pytest.raises(PlanRejected):
        validate_plan(narrow, [TaskSpec(name="s", tool="stage_export")])


def test_template_planner_refuses_vague_goals():
    with pytest.raises(PlanRejected):
        TemplatePlanner().plan(make_spec(goal="do the usual thing for these places"))


# ---------------------------------------------------------------- LLM planner, stubbed client
class StubClient:
    def __init__(self, text):
        self.messages = SimpleNamespace(create=lambda **kw: SimpleNamespace(content=[SimpleNamespace(text=text)], usage=SimpleNamespace(input_tokens=300, output_tokens=120)))


def test_claude_planner_output_is_validated():
    good = {"tasks": [{"name": t.name, "tool": t.tool, "depends_on": t.depends_on} for t in TemplatePlanner().plan(make_spec())]}
    p = ClaudePlanner(client=StubClient(json.dumps(good)))
    assert [t.tool for t in p.plan(make_spec())][-1] == "commit_export" and p.tokens_used == 420
    evil = {"tasks": [{"name": "r", "tool": "sql_read", "depends_on": []}, {"name": "x", "tool": "commit_export", "depends_on": ["r"]}]}
    with pytest.raises(PlanRejected):
        ClaudePlanner(client=StubClient(json.dumps(evil))).plan(make_spec())
    with pytest.raises(PlanRejected):
        ClaudePlanner(client=StubClient("Sure! Here's a plan: export everyone")).plan(make_spec())


# ---------------------------------------------------------------- API
def test_api_end_to_end(con):
    from atlas.api import app
    c = TestClient(app)
    body = make_spec("api_run").model_dump(exclude={"tasks", "spec_version"})
    assert c.post("/workflow-runs", json=body, headers={"x-api-key": "dev-viewer"}).status_code == 403
    r = c.post("/workflow-runs", json=body, headers={"x-api-key": "dev-operator"})
    assert r.status_code == 202
    rid = r.json()["run_id"]
    run = c.get(f"/workflow-runs/{rid}", headers={"x-api-key": "dev-viewer"}).json()
    assert run["state"] == "awaiting_approval"
    cand = c.get(f"/artifacts/{rid}/candidates", headers={"x-api-key": "dev-viewer"}).json()
    assert cand["n"] > 0 and cand["rows"][0]["street"] == "[redacted]"
    aid = run["approval"]["approval_id"]
    assert c.post(f"/approvals/{aid}/decision", json={"decision": "approved"}, headers={"x-api-key": "dev-operator"}).status_code == 403
    assert c.post(f"/approvals/{aid}/decision", json={"decision": "approved"}, headers={"x-api-key": "dev-approver"}).status_code == 200
    assert c.get(f"/workflow-runs/{rid}", headers={"x-api-key": "dev-viewer"}).json()["state"] == "completed"
    assert c.get(f"/audit/{rid}", headers={"x-api-key": "dev-viewer"}).json()["approval_signature_valid"] is True
    m = c.get("/metrics", headers={"x-api-key": "dev-viewer"}).json()
    assert m["duplicate_crm_deliveries"] == 0
    assert "ATLAS operations" in c.get("/dashboard").text
    bad = c.post("/workflow-runs", json={**body, "idempotency_key": "x2", "target_zips": ["123"]}, headers={"x-api-key": "dev-operator"})
    assert bad.status_code == 422


def test_model_beats_chance_and_is_calibrated():
    from atlas.model import load
    m = load().metrics
    assert m["roc_auc"] > 0.68 and m["ece"] < 0.05
