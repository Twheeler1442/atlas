"""Browser tests for the command center: a real server, a real worker, a real Chromium.

Skipped unless Playwright and a browser are installed. CI runs them in their own job:
    pip install playwright && python -m playwright install --with-deps chromium
    python -m pytest tests/browser
Locally, ATLAS_BROWSER=/path/to/chrome uses an installed Chrome instead of Playwright's download.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api")

ROOT = Path(__file__).resolve().parents[2]
WIDTHS = (390, 1440)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _get(url: str):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read())


def _post(url: str, body: dict | None = None):
    req = urllib.request.Request(
        url, data=json.dumps(body or {}).encode(), headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    root = tmp_path_factory.mktemp("atlas")
    port = _free_port()
    env = {
        **os.environ,
        "ATLAS_DB_PATH": str(root / "atlas.db"),
        "ATLAS_DATA_ROOT": str(root / "data"),
        "ATLAS_ARTIFACT_ROOT": str(root / "artifacts"),
        "ATLAS_PORT": str(port),
        "ATLAS_ENV": "local",
        "ATLAS_LOG_LEVEL": "WARNING",
        "PYTHONPATH": str(ROOT),
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "atlas.cli", "serve"],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            _get(f"{base}/api/v1/health")
            break
        except Exception:
            time.sleep(0.2)
    else:
        proc.kill()
        pytest.fail("server did not start")
    yield base
    proc.terminate()
    proc.wait(10)


def _wait_run(base: str, run_id: str, until, timeout: float = 240):
    end = time.time() + timeout
    while time.time() < end:
        snap = _get(f"{base}/api/v1/runs/{run_id}")
        if until(snap):
            return snap
        time.sleep(1)
    raise AssertionError(f"run {run_id} did not finish: {snap['run']['state']}")


@pytest.fixture(scope="module")
def seeded(server):
    """A: trained and compared, not locked. B: a file with no goal yet. C: a goal with blocking findings."""
    a = _post(f"{server}/api/v1/analyses/sample")
    out = _post(
        f"{server}/api/v1/analyses",
        {
            "dataset_version_id": a["dataset_version_id"],
            "target": "cancelled",
            "id": "customer_id",
            "date": "as_of",
            "positive_label": "Yes",
            "models": ["logistic", "gradient_boosting"],
        },
    )
    mv = out["mission_version"]["id"]
    for f in _get(f"{server}/api/v1/missions/{mv}/findings"):
        if f["status"] == "open" and f["proposed_action"]["kind"] in ("exclude_feature", "deduplicate_rows"):
            _post(
                f"{server}/api/v1/findings/{f['finding_id']}/disposition",
                {"status": "accepted", "actor": "t", "rationale": "fix"},
            )
    mv2 = _post(f"{server}/api/v1/missions/{mv}/versions")["id"]
    run = _post(f"{server}/api/v1/missions/{mv2}/train")["run"]["id"]
    _wait_run(server, run, lambda s: s["evaluation"] is not None)
    b = _post(f"{server}/api/v1/analyses/sample")
    c = _post(f"{server}/api/v1/analyses/sample")
    _post(
        f"{server}/api/v1/analyses",
        {
            "dataset_version_id": c["dataset_version_id"],
            "target": "cancelled",
            "id": "customer_id",
            "date": "as_of",
        },
    )
    return {"A": a["project_id"], "A_run": run, "A_mv": mv2, "B": b["project_id"], "C": c["project_id"]}


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as p:
        exe = os.environ.get("ATLAS_BROWSER")
        try:
            b = p.chromium.launch(executable_path=exe, args=["--no-sandbox"]) if exe else p.chromium.launch()
        except Exception as exc:  # no browser downloaded
            pytest.skip(f"no Chromium available: {exc}")
        yield b
        b.close()


@pytest.fixture
def page(browser):
    ctx = browser.new_context(viewport={"width": 1440, "height": 1000})
    pg = ctx.new_page()
    pg.errors = []
    pg.on("pageerror", lambda e: pg.errors.append(str(e)))
    yield pg
    ctx.close()


def state(pg, expr: str):
    return pg.evaluate(f"(() => {{ const S = window.__atlas; return {expr}; }})()")


# ---------------------------------------------------------------- release test


def test_release_path_without_a_terminal(server, page):
    pg = page
    pg.goto(server, wait_until="networkidle")
    pg.click("#sample")
    pg.wait_for_selector("#goal")
    assert pg.input_value("#goal select[name=target]") == "cancelled"
    pg.uncheck("#goal input[value=random_forest]")
    pg.uncheck("#goal input[value=gradient_boosting]")
    pg.click("#goal button.primary")
    pg.wait_for_selector(".decision h1")
    pg.click('#views button[data-view="checks"]')
    pg.wait_for_selector("form.decide")
    while (btn := pg.query_selector("form.decide[data-fix] button[value=accepted]")) is not None:
        btn.click()
        pg.wait_for_timeout(700)
    pg.wait_for_selector('[data-act="apply"]')
    assert "pending" in pg.inner_text(".decision").lower()
    pg.click('[data-act="apply"]')
    pg.wait_for_function(
        "window.__atlas.readiness && window.__atlas.readiness.next_step === 'train'", timeout=60000
    )

    # a chart bar filters the rows behind it, and the counts agree
    pg.click('#views button[data-view="data"]')
    pg.click('button[data-col="contract_type"]')
    pg.click("#col tr[data-i='0']")
    pg.wait_for_selector("#filter-note .chip-row")
    note = pg.inner_text("#filter-note")
    assert "contract_type: " in note and "training rows had the outcome" in note

    pg.click('#views button[data-view="overview"]')
    pg.click('[data-act="train"]')
    pg.wait_for_function("window.__atlas.snap && window.__atlas.snap.evaluation", timeout=240000)
    pg.click('#views button[data-view="models"]')
    pg.wait_for_selector(".decision h1")
    assert "baseline" in pg.inner_text(".decision h1").lower()
    pg.click("#approve")
    pg.check("#lock-form input[name=ok]")
    pg.click("#lock-form button.primary")
    pg.wait_for_function("window.__atlas.snap && window.__atlas.snap.final_evaluation", timeout=240000)
    pg.click('#views button[data-view="models"]')
    pg.wait_for_selector("text=Final result")
    href = pg.get_attribute("a.btn.primary", "href")
    with urllib.request.urlopen(server + href) as r:
        report = r.read().decode()
        assert "attachment" in r.headers["Content-Disposition"]
    assert "atlas_practice.csv" in report and "Locked holdout evaluation" in report
    assert pg.errors == []
    # a refresh restores the same selection and starts nothing new
    runs_before = len(_get(f"{server}/api/v1/projects/{state(pg, 'S.projectId')}")["runs"])
    pg.reload(wait_until="networkidle")
    pg.wait_for_function("window.__atlas.snap")
    assert len(_get(f"{server}/api/v1/projects/{state(pg, 'S.projectId')}")["runs"]) == runs_before


# ---------------------------------------------------------------- selection consistency


def test_rapid_switching_with_out_of_order_responses(server, seeded, page):
    pg = page
    import random

    rnd = random.Random(7)

    def slow(route):
        time.sleep(rnd.uniform(0, 0.6))  # responses come back in a shuffled order
        route.continue_()

    pg.route("**/api/v1/**", slow)
    pg.goto(server, wait_until="networkidle")
    order = ["A", "B", "C", "A", "B", "A", "C", "B"]
    for key in order:
        pg.select_option("#project", seeded[key])
        pg.wait_for_timeout(rnd.choice([0, 50, 150]))
    pg.unroute("**/api/v1/**")
    final = order[-1]
    pg.wait_for_function(f"window.__atlas.projectId === '{seeded[final]}' && window.__atlas.project")
    pg.wait_for_timeout(2500)
    assert state(pg, "S.projectId") == seeded[final]
    assert state(pg, "S.project.id") == seeded[final]
    # B has no goal and no runs: nothing from A may remain on screen
    assert state(pg, "S.snap") is None and state(pg, "S.runId") is None
    text = pg.inner_text("body").lower()  # headings are uppercased by CSS
    assert "beat the baseline" not in text and "scored once" not in text
    assert "file checked. ready to review." in text

    pg.select_option("#project", seeded["C"])
    pg.wait_for_function(f"window.__atlas.projectId === '{seeded['C']}' && window.__atlas.readiness")
    assert state(pg, "S.readiness.next_step") == "decide_findings"
    assert state(pg, "S.mv.project_id") == seeded["C"]
    assert pg.errors == []


def test_url_restores_and_rejects_foreign_ids(server, seeded, page):
    pg = page
    pg.goto(f"{server}/?project={seeded['A']}&run={seeded['A_run']}&view=models", wait_until="networkidle")
    pg.wait_for_function("window.__atlas.snap")
    assert state(pg, "S.runId") == seeded["A_run"]
    # a run id from another project must not be shown under this one
    pg.goto(f"{server}/?project={seeded['C']}&run={seeded['A_run']}&view=models", wait_until="networkidle")
    pg.wait_for_function("window.__atlas.mv")
    assert state(pg, "S.runId") is None and state(pg, "S.snap") is None


# ---------------------------------------------------------------- decisions


def test_override_requires_a_written_reason(server, seeded, page):
    pg = page
    pg.goto(f"{server}/?project={seeded['A']}&view=models", wait_until="networkidle")
    pg.wait_for_selector("text=Every model type")
    btn = pg.query_selector("[data-override]")
    if btn is None:
        pytest.skip("only one model type beat the comparison in this seed")
    btn.click()
    pg.check("#lock-form input[name=ok]")
    pg.click("#lock-form button.primary")  # empty reason: the browser refuses to submit
    pg.wait_for_timeout(800)
    assert _get(f"{server}/api/v1/runs/{seeded['A_run']}")["selection_lock"] is None
    assert pg.query_selector("#lock-form textarea[required]") is not None


def test_task_graph_works_from_the_keyboard(server, seeded, page):
    pg = page
    pg.goto(f"{server}/?project={seeded['A']}&view=pipeline", wait_until="networkidle")
    pg.wait_for_selector("#graph .node")
    pg.focus("#graph .node")
    pg.keyboard.press("Enter")
    pg.wait_for_selector("#inspector h3")
    assert pg.inner_text("#inspector h3") == "split"
    pg.click("#tasklist button >> nth=1")
    pg.wait_for_function("document.querySelector('#inspector h3').textContent !== 'split'")


# ---------------------------------------------------------------- layout


@pytest.mark.parametrize("width", WIDTHS)
def test_no_view_is_wider_than_the_screen(server, seeded, browser, width):
    ctx = browser.new_context(viewport={"width": width, "height": 900})
    pg = ctx.new_page()
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    try:
        pg.goto(server, wait_until="networkidle")
        assert pg.evaluate("document.documentElement.scrollWidth") <= width + 1, "start"
        for view in ("overview", "data", "checks", "models", "variables", "pipeline"):
            pg.goto(f"{server}/?project={seeded['A']}&view={view}", wait_until="networkidle")
            pg.wait_for_timeout(1200)
            assert pg.evaluate("document.documentElement.scrollWidth") <= width + 1, view
        pg.goto(f"{server}/?project={seeded['B']}&view=goal", wait_until="networkidle")
        pg.wait_for_selector("#goal")
        assert pg.evaluate("document.documentElement.scrollWidth") <= width + 1, "goal"
        assert errors == []
    finally:
        ctx.close()
