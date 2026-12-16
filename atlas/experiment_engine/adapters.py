"""Model adapters: the only model code ATLAS will execute (an allowlist, not a plugin system).

An adapter declares the tasks and outputs it supports and a strict parameter schema; it builds a complete
unfitted pipeline (feature preprocessor + estimator) so fitting is always confined to a training fold.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import Field, ValidationError
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from atlas.contracts.models import Strict

# scikit-learn 1.10 renamed the inverse regularization strength C to alpha = 1 / C (same model).
_USES_ALPHA = "alpha" in LogisticRegression().get_params()


class AdapterError(ValueError):
    pass


class PriorParams(Strict):
    pass


class LogisticParams(Strict):
    C: float = Field(default=1.0, gt=0, le=1e4)
    class_weight: Literal["balanced"] | None = None
    max_iter: int = Field(default=2000, ge=100, le=20000)


class GradientBoostingParams(Strict):
    learning_rate: float = Field(default=0.1, gt=0, le=1)
    max_iter: int = Field(default=200, ge=10, le=2000)
    max_leaf_nodes: int = Field(default=31, ge=4, le=255)
    min_samples_leaf: int = Field(default=20, ge=1, le=1000)
    l2_regularization: float = Field(default=0.0, ge=0, le=100)


class RandomForestParams(Strict):
    n_estimators: int = Field(default=300, ge=10, le=2000)
    max_depth: int | None = Field(default=None, ge=2, le=64)
    min_samples_leaf: int = Field(default=5, ge=1, le=1000)
    max_features: Literal["sqrt", "log2"] | float = "sqrt"
    class_weight: Literal["balanced", "balanced_subsample"] | None = None


@dataclass(frozen=True)
class Adapter:
    name: str
    version: str
    supported_tasks: tuple[str, ...]
    outputs: tuple[str, ...]
    params_model: type[Strict]
    description: str

    def validate_params(self, params: dict) -> dict:
        try:
            return self.params_model.model_validate(params).model_dump(mode="json")
        except ValidationError as exc:
            raise AdapterError(f"invalid parameters for {self.name}: {exc.errors()}") from exc

    def estimator(self, params: dict, seed: int) -> BaseEstimator:
        p = self.validate_params(params)
        if self.name == "prior_baseline":
            return DummyClassifier(strategy="prior")
        if self.name == "logistic":
            strength = {"alpha": 1.0 / p["C"]} if _USES_ALPHA else {"C": p["C"]}
            return LogisticRegression(
                **strength,
                class_weight=p["class_weight"],
                max_iter=p["max_iter"],
                solver="lbfgs",
                random_state=seed,
            )
        if self.name == "random_forest":
            return RandomForestClassifier(
                n_estimators=p["n_estimators"],
                max_depth=p["max_depth"],
                min_samples_leaf=p["min_samples_leaf"],
                max_features=p["max_features"],
                class_weight=p["class_weight"],
                n_jobs=1,
                random_state=seed,
            )
        if self.name == "gradient_boosting":
            # fixed iteration count (no early stopping) so a trial reproduces exactly from its manifest
            return HistGradientBoostingClassifier(
                learning_rate=p["learning_rate"],
                max_iter=p["max_iter"],
                max_leaf_nodes=p["max_leaf_nodes"],
                min_samples_leaf=p["min_samples_leaf"],
                l2_regularization=p["l2_regularization"],
                early_stopping=False,
                random_state=seed,
            )
        raise AdapterError(f"no estimator for {self.name}")  # pragma: no cover

    def build(self, params: dict, preprocessor: ColumnTransformer, seed: int) -> Pipeline:
        return Pipeline([("features", preprocessor), ("model", self.estimator(params, seed))])


ADAPTERS: dict[str, Adapter] = {
    "prior_baseline": Adapter(
        name="prior_baseline",
        version="1.0.0",
        supported_tasks=("binary_classification",),
        outputs=("probability",),
        params_model=PriorParams,
        description="Predicts the training-fold positive rate for every row. The reference every candidate must beat.",
    ),
    "logistic": Adapter(
        name="logistic",
        version="1.0.0",
        supported_tasks=("binary_classification",),
        outputs=("probability",),
        params_model=LogisticParams,
        description="L2-regularized logistic regression (lbfgs) on standardized numeric and one-hot categorical features.",
    ),
    "random_forest": Adapter(
        name="random_forest",
        version="1.0.0",
        supported_tasks=("binary_classification",),
        outputs=("probability",),
        params_model=RandomForestParams,
        description="Many decision trees averaged together: robust, handles interactions, little tuning needed.",
    ),
    "gradient_boosting": Adapter(
        name="gradient_boosting",
        version="1.0.0",
        supported_tasks=("binary_classification",),
        outputs=("probability",),
        params_model=GradientBoostingParams,
        description="Histogram gradient-boosted trees: picks up thresholds and interactions a linear model cannot.",
    ),
}


def get_adapter(name: str) -> Adapter:
    try:
        return ADAPTERS[name]
    except KeyError as exc:
        raise AdapterError(f"adapter {name!r} is not allowlisted") from exc
