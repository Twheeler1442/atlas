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
from atlas.metadata import dumps

FEATURE_ENGINE_VERSION = "1.0.0"
MISSING_CATEGORY = "__missing__"


class TransformSpec(Strict):
    name: str
    inputs: list[str]
    algorithm: Literal["numeric_median_impute_indicator_standardize", "categorical_missing_level_onehot"]
    fit_scope: Literal["training_fold"] = "training_fold"
    missing_behavior: str
    unknown_behavior: str
    params: dict[str, Any] = Field(default_factory=dict)


class FeaturePlan(Strict):
    version: int = 1
    engine_version: str = FEATURE_ENGINE_VERSION
    mission_version: int
    numeric: list[str]
    categorical: list[str]
    dropped: dict[str, str]
    transforms: list[TransformSpec]

    def content_hash(self) -> str:
        return hashlib.sha256(dumps(self.model_dump(mode="json")).encode()).hexdigest()

    @property
    def input_columns(self) -> list[str]:
        return [*self.numeric, *self.categorical]


def plan_features(mission: MissionContract, profile: dict[str, Any]) -> FeaturePlan:
    roles = {
        mission.target: "target",
        mission.entity_key: "entity key (grouping identity, not a feature)",
        mission.prediction_timestamp: "prediction timestamp (defines the split, not a feature)",
    }
    dropped: dict[str, str] = {}
    numeric: list[str] = []
    categorical: list[str] = []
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
        elif lt == LogicalType.DATETIME:
            dropped[name] = "raw datetime; needs an explicit prediction-time-safe derived feature (planned)"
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
    return FeaturePlan(
        mission_version=mission.version,
        numeric=numeric,
        categorical=categorical,
        dropped=dropped,
        transforms=transforms,
    )


def to_float_frame(x: Any) -> np.ndarray:
    df = pd.DataFrame(x)
    return df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)


def to_category_frame(x: Any) -> np.ndarray:
    df = pd.DataFrame(x)
    return df.apply(lambda s: s.map(lambda v: MISSING_CATEGORY if pd.isna(v) else str(v))).to_numpy(
        dtype=object
    )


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
        elif name == "categorical":
            enc = trans.named_steps["onehot"]
            out["categorical"] = {
                "columns": list(cols),
                "levels": {c: [str(v) for v in cats] for c, cats in zip(cols, enc.categories_, strict=True)},
            }
    return out
