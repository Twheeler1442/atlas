import pytest
from pydantic import ValidationError

from atlas.config import ConfigError, load_settings
from atlas.contracts import MissionContract, ProposedAction, validate_payload
from tests.conftest import contract_for


def test_settings_defaults_are_local_and_closed():
    s = load_settings({})
    assert s.host == "127.0.0.1"
    assert s.allow_external_raw_data is False
    assert s.llm_provider == "none"


@pytest.mark.parametrize(
    "env",
    [
        {"ATLAS_ALLOW_EXTERNAL_RAW_DATA": "true"},
        {"ATLAS_HOST": "0.0.0.0"},
        {"ATLAS_MAX_TRIALS": "0"},
        {"ATLAS_LLM_PROVIDER": "openai"},
        {"ATLAS_ENV": "production"},
    ],
)
def test_unsafe_or_invalid_settings_fail_at_startup(env):
    with pytest.raises(ConfigError):
        load_settings(env)


def test_mission_requires_baseline():
    c = contract_for("dsv_x", model_families=["logistic"])
    with pytest.raises(ValidationError, match="baseline"):
        MissionContract.model_validate(c)


def test_mission_rejects_unknown_keys():
    c = contract_for("dsv_x")
    c["allow_deploy_to_prod"] = True
    with pytest.raises(ValidationError):
        MissionContract.model_validate(c)


def test_metric_direction_must_match_definition():
    c = contract_for("dsv_x", metric={"name": "log_loss", "direction": "maximize"})
    with pytest.raises(ValidationError, match="minimize"):
        MissionContract.model_validate(c)


def test_external_raw_transfer_cannot_be_enabled_in_contract():
    c = contract_for("dsv_x", data_policy={"raw_external_transfer": True})
    with pytest.raises(ValidationError):
        MissionContract.model_validate(c)


def test_search_space_only_for_allowed_families():
    c = contract_for("dsv_x", search={"random_forest": {"n_estimators": [100]}})
    with pytest.raises(ValidationError):
        MissionContract.model_validate(c)


def test_with_changes_creates_new_version_without_mutating():
    c = MissionContract.model_validate(contract_for("dsv_x"))
    c2 = c.with_changes(excluded_features=["termination_date"])
    assert (c.version, c.excluded_features) == (1, [])
    assert (c2.version, c2.excluded_features) == (2, ["termination_date"])


def test_exclude_action_requires_column():
    with pytest.raises(ValidationError):
        ProposedAction(kind="exclude_feature")


def test_event_payloads_are_validated_per_kind():
    validate_payload("run.blocked", {"reasons": ["x"]})
    with pytest.raises(ValueError, match="unknown event kind"):
        validate_payload("model.deployed_to_prod", {})
    with pytest.raises(ValidationError):
        validate_payload("run.blocked", {"reasons": ["x"], "extra": 1})
