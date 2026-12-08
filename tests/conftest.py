import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from atlas import data, db  # noqa: E402
from atlas.cli import ALL_TOOLS  # noqa: E402
from atlas.spec import WorkflowSpec  # noqa: E402

_TEMPLATE = None


@pytest.fixture()
def con(tmp_path, monkeypatch):
    global _TEMPLATE
    import shutil
    if _TEMPLATE is None:
        _TEMPLATE = tmp_path.parent / "atlas_template.db"
        c = db.connect(str(_TEMPLATE))
        db.init(c)
        data.seed_business_data(c)
        c.close()
    p = tmp_path / "t.db"
    shutil.copy(_TEMPLATE, p)
    monkeypatch.setenv("ATLAS_DB", str(p))
    c = db.connect(str(p))
    yield c
    c.close()


def make_spec(key="t_run", zips=("80903", "80904", "80905"), **kw) -> WorkflowSpec:
    base = dict(workflow_id=key, goal="Stage eligible new serviceable addresses for the weekly mailer campaign",
                target_zips=list(zips), as_of="2026-12-07", allowed_tools=ALL_TOOLS, idempotency_key=key)
    base.update(kw)
    return WorkflowSpec(**base)
