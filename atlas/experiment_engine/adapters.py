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
}


def get_adapter(name: str) -> Adapter:
    try:
        return ADAPTERS[name]
    except KeyError as exc:
        raise AdapterError(f"adapter {name!r} is not allowlisted") from exc
