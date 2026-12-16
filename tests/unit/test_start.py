"""`atlas start` on a user's own file: column suggestions, validation before anything is registered,
and labels that are not 0/1."""

import pytest

from atlas.service import CommandRejected
from atlas.start import resolve_positive_label, start


@pytest.fixture
def user_csv(small_data, tmp_path):
    df = small_data[0].rename(
        columns={"subscriber_id": "customer_id", "snapshot_date": "as_of", "churn_30d": "cancelled"}
    )
    df["cancelled"] = df["cancelled"].map({1: "Yes", 0: "No"})
    p = tmp_path / "customers.csv"
    df.to_csv(p, index=False)
    return p, df


def _count(a, table):
    return a.db.one(f"SELECT COUNT(*) AS n FROM {table}")["n"]


def test_without_columns_it_only_suggests_and_registers_nothing(atlas, user_csv):
    path, _ = user_csv
    out = start(atlas, path)
    assert out["mode"] == "inspect"
    assert out["suggest"].target[0] == "cancelled"
    assert out["suggest"].entity[0] == "customer_id"
    assert out["suggest"].date[0] == "as_of"
    assert _count(atlas, "dataset_versions") == 0


def test_start_registers_and_investigates_with_a_yes_no_target(atlas, user_csv):
    path, df = user_csv
    out = start(atlas, path, target="cancelled", entity="customer_id", date="as_of")
    assert out["mode"] == "started"
    assert out["contract"]["positive_label"] == "Yes"
    checks = {f["check"]: f for f in out["findings"]}
    assert "post_outcome_feature" in checks and "target_proxy" in checks
    rate = (df["cancelled"] == "Yes").mean()
    if "rare_positive_class" in checks:
        assert checks["rare_positive_class"]["evidence"]["positive_rate"] == pytest.approx(rate, abs=1e-6)
    # the profiler reads the same positive label the splits use
    profile_rate = [f for f in out["findings"] if f["check"] == "rare_positive_class"]
    assert rate > 0 and (not profile_rate or profile_rate[0]["evidence"]["positive_rate"] > 0)


def test_bad_input_is_refused_before_anything_is_registered(atlas, user_csv, tmp_path):
    path, df = user_csv
    with pytest.raises(CommandRejected, match="not columns"):
        start(atlas, path, target="nope", entity="customer_id", date="as_of")
    with pytest.raises(CommandRejected, match="exactly two"):
        start(atlas, path, target="plan", entity="customer_id", date="as_of")
    with pytest.raises(CommandRejected, match="three different"):
        start(atlas, path, target="cancelled", entity="as_of", date="as_of")
    assert _count(atlas, "dataset_versions") == 0


def test_positive_label_guessing():
    import pandas as pd

    assert resolve_positive_label(pd.Series([0, 1, 1], name="y"), None) == 1
    assert resolve_positive_label(pd.Series(["No", "Yes"], name="y"), None) == "Yes"
    assert resolve_positive_label(pd.Series(["bad", "good"], name="y"), "bad") == "bad"
    with pytest.raises(CommandRejected, match="--positive-label"):
        resolve_positive_label(pd.Series(["red", "blue"], name="y"), None)


def test_accepting_the_random_split_finding_switches_to_a_group_split(atlas, user_csv):
    from atlas.contracts import Disposition

    path, _ = user_csv
    out = start(
        atlas, path, target="cancelled", entity="customer_id", date="as_of", split="stratified_random"
    )
    f = next(x for x in out["findings"] if x["check"] == "repeated_entities_random_split")
    atlas.disposition(
        f["finding_id"], Disposition(status="accepted", actor="user:test", rationale="one side")
    )
    blocked = atlas._gate(out["mission"]["id"], atlas_contract(atlas, out["mission"]["id"]))
    assert any("split is still stratified_random" in r for r in blocked)
    new = atlas.apply_accepted_findings(out["mission"]["id"], actor="user:test")
    assert new["contract"]["validation"]["strategy"] == "group"
    assert new["contract"]["validation"]["group_key"] == "customer_id"


def atlas_contract(a, mission_version_id):
    from atlas.contracts import MissionContract

    return MissionContract.model_validate(a.mission_version(mission_version_id)["contract"])
