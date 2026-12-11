import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from atlas.config import load_settings
from atlas.contracts import MetricScope, MissionContract, TaskKind
from atlas.coordinator.plan import Dependency, Plan, PlannedTask, build_experiment_plan, validate_plan
from atlas.data_engine.profile import profile_frame
from atlas.evaluation.metrics import GroupBootstrap, compute, metric_records, paired_delta
from atlas.experiment_engine.adapters import AdapterError, get_adapter
from atlas.feature_engine import build_preprocessor, fitted_summary, plan_features
from tests.conftest import contract_for

SETTINGS = load_settings({})


def _mission(**changes) -> MissionContract:
    return MissionContract.model_validate(contract_for("dsv_x", **changes))


# ------------------------------------------------------------------ features


def test_feature_plan_drops_roles_identifiers_and_raw_dates(small_data):
    df, _ = small_data
    m = _mission(excluded_features=["save_desk_contact_30d"])
    plan = plan_features(m, profile_frame(df))
    assert {
        "churn_30d",
        "subscriber_id",
        "snapshot_date",
        "record_id",
        "termination_date",
        "last_payment_date",
        "save_desk_contact_30d",
    } <= set(plan.dropped)
    assert "tenure_months" in plan.numeric and "plan" in plan.categorical
    assert plan.content_hash() == plan_features(m, profile_frame(df)).content_hash()


def test_preprocessing_is_fitted_on_the_training_rows_only(small_data):
    df, _ = small_data
    plan = plan_features(_mission(), profile_frame(df))
    train, other = df.iloc[:3000].copy(), df.iloc[3000:].copy()
    other["tenure_months"] = 10_000  # extreme values outside the fit scope
    pre = build_preprocessor(plan).fit(train[plan.input_columns])
    summary = fitted_summary(pre)
    assert summary["numeric"]["medians"]["tenure_months"] == pytest.approx(train["tenure_months"].median())
    unseen = other[plan.input_columns].head(5).copy()
    unseen["plan"] = "never_seen_level"
    out = pre.transform(unseen)  # unknown levels encode as zeros instead of failing
    assert out.shape[0] == 5 and np.isfinite(out).all()


# ------------------------------------------------------------------ metrics


def test_average_precision_matches_its_definition():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = rng.random(500)
    assert compute("average_precision", y, p) == pytest.approx(average_precision_score(y, p))


def test_undefined_metrics_are_none_not_zero():
    y = np.zeros(20, dtype=int)
    p = np.linspace(0, 1, 20)
    assert compute("roc_auc", y, p) is None
    assert compute("average_precision", y, p) is None
    recs = {r.name: r for r in metric_records(y, p, MetricScope.VALIDATION)}
    assert recs["roc_auc"].value is None and "undefined" in recs["roc_auc"].note
    assert recs["brier"].value is not None


def test_group_bootstrap_resamples_whole_groups():
    groups = np.repeat(np.arange(50), 4)
    boot = GroupBootstrap(groups, n_resamples=10, seed=1)
    for idx in boot.indices():
        counts = pd.Series(groups[idx]).value_counts()
        assert (counts % 4 == 0).all()  # a group comes in whole or not at all


def test_paired_delta_is_positive_when_candidate_is_better():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 400)
    good = np.clip(y * 0.6 + rng.random(400) * 0.4, 0, 1)
    flat = np.full(400, y.mean())
    groups = np.arange(400)
    res = GroupBootstrap(groups, 60, 3).indices()
    assert paired_delta("average_precision", y, good, flat, res)["ci_low"] > 0
    assert paired_delta("brier", y, good, flat, res)["delta"] > 0  # minimized metric, sign flipped


# ------------------------------------------------------------------ plans


def test_template_plan_is_valid():
    m = _mission()
    plan = build_experiment_plan(m)
    assert validate_plan(plan, m, SETTINGS) == []
    assert [t.spec["adapter"] for t in plan.trials] == ["prior_baseline"] + ["logistic"] * 4


def test_plan_over_budget_is_rejected():
    m = _mission(budget={"max_trials": 3})
    assert any("exceed" in r for r in validate_plan(build_experiment_plan(m), m, SETTINGS))


def _plan_with(tasks, m):
    return Plan(mission_version=m.version, proposed_by="test", tasks=tasks)


def test_plan_validator_does_not_trust_its_input():
    m = _mission()
    base = build_experiment_plan(m)
    bad = json.loads(base.model_dump_json())
    bad["tasks"][1]["spec"]["adapter"] = "random_forest"
    reasons = validate_plan(Plan.model_validate(bad), m, SETTINGS)
    assert any("not allowed" in r for r in reasons)

    cyc = [
        PlannedTask(name="split", kind=TaskKind.SPLIT, deps=[Dependency(task="evaluate")]),
        PlannedTask(
            name="trial_prior_baseline_00",
            kind=TaskKind.TRIAL,
            spec={"adapter": "prior_baseline", "params": {}, "seed": 1},
            deps=[Dependency(task="split")],
        ),
        PlannedTask(
            name="evaluate",
            kind=TaskKind.EVALUATE,
            deps=[Dependency(task="trial_prior_baseline_00", require="terminal")],
        ),
    ]
    assert any("cycle" in r for r in validate_plan(_plan_with(cyc, m), m, SETTINGS))

    params = json.loads(base.model_dump_json())
    params["tasks"][2]["spec"]["params"] = {"C": -1}
    assert any("invalid parameters" in r for r in validate_plan(Plan.model_validate(params), m, SETTINGS))

    no_base = [t for t in base.tasks if t.spec.get("adapter") != "prior_baseline"]
    for t in no_base:
        t.deps = [d for d in t.deps if d.task != "trial_prior_baseline_00"]
    assert any("baseline" in r for r in validate_plan(_plan_with(no_base, m), m, SETTINGS))

    sneaky = [*base.tasks, PlannedTask(name="final_test", kind=TaskKind.FINAL_TEST)]
    assert any("final_test" in r for r in validate_plan(_plan_with(sneaky, m), m, SETTINGS))


def test_adapters_are_an_allowlist():
    with pytest.raises(AdapterError):
        get_adapter("subprocess_shell")
    with pytest.raises(AdapterError):
        get_adapter("logistic").validate_params({"C": 1.0, "solver": "saga"})
