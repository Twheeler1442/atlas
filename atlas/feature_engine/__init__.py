"""Declarative feature plans compiled into fold-safe scikit-learn pipelines.

A FeaturePlan says which columns become features, how, and why every other column was dropped.
Compilation produces an unfitted ColumnTransformer; it is fitted only inside a training fold, and the
fitted transformer ships inside the model package so serving never reconstructs transformations.
"""

from __future__ import annotations

import hashlib
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import Field
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from atlas.contracts import LogicalType, MissionContract
from atlas.contracts.models import Strict
from atlas.data_engine.profile import parse_datetime
from atlas.metadata import dumps

FEATURE_ENGINE_VERSION = "1.1.0"
MISSING_CATEGORY = "__missing__"


class TransformSpec(Strict):
    name: str
    inputs: list[str]
    algorithm: Literal[
        "numeric_median_impute_indicator_standardize",
        "categorical_missing_level_onehot",
        "days_before_prediction_impute_indicator_standardize",
    ]
    fit_scope: Literal["training_fold"] = "training_fold"
    missing_behavior: str
    unknown_behavior: str
    params: dict[str, Any] = Field(default_factory=dict)


class DerivedFeature(Strict):
    """A variable ATLAS builds itself. Row-wise, so nothing is fitted and it cannot see other rows."""

    name: str
    source: str
    kind: Literal["days_before_prediction"] = "days_before_prediction"
    rule: str


class FeaturePlan(Strict):
    version: int = 1
    engine_version: str = FEATURE_ENGINE_VERSION
    mission_version: int
    numeric: list[str]
    categorical: list[str]
    dropped: dict[str, str]
    transforms: list[TransformSpec]
    derived: list[DerivedFeature] = Field(default_factory=list)
    prediction_timestamp: str | None = None

    def content_hash(self) -> str:
        data = self.model_dump(mode="json")
        if not data["derived"]:
            # plans without derived features hash exactly as they did before derived features existed
            data.pop("derived")
            data.pop("prediction_timestamp")
            data["engine_version"] = (
                "1.0.0" if data["engine_version"] == FEATURE_ENGINE_VERSION else data["engine_version"]
            )
        return hashlib.sha256(dumps(data).encode()).hexdigest()

    @property
    def date_inputs(self) -> list[str]:
        return [self.prediction_timestamp, *(d.source for d in self.derived)] if self.derived else []

    @property
    def input_columns(self) -> list[str]:
        return [*self.numeric, *self.categorical, *self.date_inputs]


def plan_features(mission: MissionContract, profile: dict[str, Any]) -> FeaturePlan:
    roles = {
        mission.target: "target",
        mission.entity_key: "entity key (grouping identity, not a feature)",
        mission.prediction_timestamp: "prediction timestamp (defines the split, not a feature)",
    }
    dropped: dict[str, str] = {}
    numeric: list[str] = []
    categorical: list[str] = []
    derived: list[DerivedFeature] = []
    excluded = set(mission.excluded_features)
    for col in profile["columns"]:
        name = col["name"]
        lt = col["logical_type"]
        if name in roles:
            dropped[name] = roles[name]
        elif name in excluded:
            dropped[name] = "excluded by mission contract"
        elif lt == LogicalType.NUMERIC:
            numeric.append(name)
        elif lt in (LogicalType.CATEGORICAL, LogicalType.BOOLEAN):
            categorical.append(name)
        elif lt == LogicalType.DATETIME and mission.engineer_date_features:
            derived.append(
                DerivedFeature(
                    name=f"days_since_{name}",
                    source=name,
                    rule=f"days from {name} to {mission.prediction_timestamp}; values after the prediction date are treated as missing",
                )
            )
            dropped[name] = f"raw datetime; used through the derived feature days_since_{name}"
        elif lt == LogicalType.DATETIME:
            dropped[name] = "raw datetime; turn on engineer_date_features to derive days-before-prediction"
        elif lt == LogicalType.IDENTIFIER:
            dropped[name] = "identifier; would let a model memorize rows"
        elif lt == LogicalType.TEXT:
            dropped[name] = "free text; not processed in this release"
        elif lt == LogicalType.CONSTANT:
            dropped[name] = "constant; carries no information"
        else:  # pragma: no cover - LogicalType is closed
            dropped[name] = f"unsupported logical type {lt}"
    transforms: list[TransformSpec] = []
    if numeric:
        transforms.append(
            TransformSpec(
                name="numeric",
                inputs=numeric,
                algorithm="numeric_median_impute_indicator_standardize",
                missing_behavior="median of the training fold, plus a 0/1 missing indicator per column with any missing value in that fold",
                unknown_behavior="non-numeric values coerced to missing",
            )
        )
    if categorical:
        transforms.append(
            TransformSpec(
                name="categorical",
                inputs=categorical,
                algorithm="categorical_missing_level_onehot",
                missing_behavior=f"missing becomes its own level {MISSING_CATEGORY!r}",
                unknown_behavior="levels unseen in the training fold encode as all zeros",
            )
        )
    if derived:
        transforms.append(
            TransformSpec(
                name="dates",
                inputs=[mission.prediction_timestamp, *(d.source for d in derived)],
                algorithm="days_before_prediction_impute_indicator_standardize",
                missing_behavior="missing or after-prediction dates become missing; median of the training fold, plus a 0/1 missing indicator",
                unknown_behavior="unparseable dates coerced to missing",
            )
        )
    return FeaturePlan(
        mission_version=mission.version,
        numeric=numeric,
        categorical=categorical,
        dropped=dropped,
        transforms=transforms,
        derived=derived,
        prediction_timestamp=mission.prediction_timestamp if derived else None,
    )


def to_float_frame(x: Any) -> np.ndarray:
    df = pd.DataFrame(x)
    return df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)


def to_category_frame(x: Any) -> np.ndarray:
    df = pd.DataFrame(x)
    return df.apply(lambda s: s.map(lambda v: MISSING_CATEGORY if pd.isna(v) else str(v))).to_numpy(
        dtype=object
    )


def days_before_prediction(x: Any) -> np.ndarray:
    """First column is the prediction timestamp; every other column becomes days before it.
    A date after the prediction timestamp is not knowable at prediction time, so it becomes missing."""
    df = pd.DataFrame(x)
    pred = parse_datetime(df.iloc[:, 0])
    out = []
    for i in range(1, df.shape[1]):
        days = (pred - parse_datetime(df.iloc[:, i])).dt.total_seconds() / 86400.0
        out.append(days.where(days >= 0))
    return pd.concat(out, axis=1).to_numpy(dtype=float)


def days_feature_names(transformer: Any, input_features: Any) -> np.ndarray:
    return np.asarray([f"days_since_{c}" for c in list(input_features)[1:]], dtype=object)


def build_preprocessor(plan: FeaturePlan) -> ColumnTransformer:
    parts = []
    if plan.numeric:
        parts.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("coerce", FunctionTransformer(to_float_frame, feature_names_out="one-to-one")),
                        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                plan.numeric,
            )
        )
    if plan.categorical:
        parts.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("coerce", FunctionTransformer(to_category_frame, feature_names_out="one-to-one")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                plan.categorical,
            )
        )
    if plan.derived:
        parts.append(
            (
                "dates",
                Pipeline(
                    [
                        (
                            "days",
                            FunctionTransformer(days_before_prediction, feature_names_out=days_feature_names),
                        ),
                        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                plan.date_inputs,
            )
        )
    if not parts:
        raise ValueError("feature plan has no usable input columns")
    return ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=True)


def fitted_summary(preprocessor: ColumnTransformer) -> dict[str, Any]:
    """Learned parameters, recorded so a reviewer can see exactly what the training fold taught the pipeline."""
    out: dict[str, Any] = {"feature_names_out": [str(n) for n in preprocessor.get_feature_names_out()]}
    for name, trans, cols in preprocessor.transformers_:
        if name == "numeric":
            imp = trans.named_steps["impute"]
            sc = trans.named_steps["scale"]
            out["numeric"] = {
                "columns": list(cols),
                "medians": dict(zip(cols, map(float, imp.statistics_), strict=True)),
                "missing_indicator_columns": [cols[i] for i in imp.indicator_.features_]
                if imp.indicator_
                else [],
                "scale_mean": [float(v) for v in sc.mean_],
                "scale_std": [float(v) for v in sc.scale_],
            }
        elif name == "dates":
            imp = trans.named_steps["impute"]
            derived = [f"days_since_{c}" for c in list(cols)[1:]]
            out["dates"] = {
                "prediction_timestamp": cols[0],
                "derived": derived,
                "medians_days": dict(zip(derived, map(float, imp.statistics_), strict=False)),
            }
        elif name == "categorical":
            enc = trans.named_steps["onehot"]
            out["categorical"] = {
                "columns": list(cols),
                "levels": {c: [str(v) for v in cats] for c, cats in zip(cols, enc.categories_, strict=True)},
            }
    return out
