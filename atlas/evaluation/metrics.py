"""Metric definitions and uncertainty.

Each metric has one written definition; two numbers are comparable only if they share it. A metric that is
undefined for a sample (for example ROC AUC with one class) is reported as None, never as 0.
Bootstrap intervals resample the independent unit (the entity), not rows, because rows of the same
subscriber are correlated.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from atlas.contracts import MetricRecord, MetricScope

METRICS_VERSION = "1.0.0"

DEFINITIONS: dict[str, str] = {
    "average_precision": (
        "sklearn.metrics.average_precision_score (v1): sum over thresholds of (R_n - R_{n-1}) * P_n on the "
        "positive-class probability; step-wise, not a trapezoidal PR-AUC"
    ),
    "roc_auc": "sklearn.metrics.roc_auc_score (v1) on the positive-class probability",
    "log_loss": "sklearn.metrics.log_loss (v1), natural log, probabilities clipped by sklearn",
    "brier": "sklearn.metrics.brier_score_loss (v1): mean squared error of the positive-class probability",
    "prevalence": "share of positive labels in the scored rows",
}

DIRECTION = {
    "average_precision": "maximize",
    "roc_auc": "maximize",
    "log_loss": "minimize",
    "brier": "minimize",
}
REPORTED = ("average_precision", "roc_auc", "log_loss", "brier")


def _both_classes(y: np.ndarray) -> bool:
    return len(np.unique(y)) == 2


def compute(name: str, y: np.ndarray, p: np.ndarray) -> float | None:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if len(y) == 0:
        return None
    if name == "prevalence":
        return float(y.mean())
    if name in ("average_precision", "roc_auc") and not _both_classes(y):
        return None
    if name == "average_precision":
        return float(average_precision_score(y, p))
    if name == "roc_auc":
        return float(roc_auc_score(y, p))
    if name == "log_loss":
        return float(log_loss(y, p, labels=[0, 1]))
    if name == "brier":
        return float(brier_score_loss(y, p))
    raise KeyError(f"no definition for metric {name!r}")


class GroupBootstrap:
    """Resample whole groups with replacement. The same draws are reused for every candidate, which
    makes paired comparisons possible."""

    def __init__(self, groups: np.ndarray, n_resamples: int, seed: int):
        codes, self.uniq = _codes(groups)
        self.members = [np.flatnonzero(codes == k) for k in range(len(self.uniq))]
        rng = np.random.default_rng(seed)
        self.draws = [rng.integers(0, len(self.uniq), len(self.uniq)) for _ in range(n_resamples)]
        self.n_resamples = n_resamples
        self.seed = seed

    def indices(self) -> list[np.ndarray]:
        return [np.concatenate([self.members[g] for g in d]) for d in self.draws]


def _codes(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uniq, codes = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    return codes, uniq


def bootstrap_ci(
    metric: Callable[[np.ndarray, np.ndarray], float | None],
    y: np.ndarray,
    p: np.ndarray,
    resamples: list[np.ndarray],
    alpha: float = 0.05,
) -> tuple[float | None, float | None, int]:
    vals = [v for idx in resamples if (v := metric(y[idx], p[idx])) is not None]
    if len(vals) < max(20, len(resamples) // 2):
        return None, None, len(vals)
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi), len(vals)


def paired_delta(
    name: str,
    y: np.ndarray,
    p_candidate: np.ndarray,
    p_baseline: np.ndarray,
    resamples: list[np.ndarray],
    alpha: float = 0.05,
) -> dict[str, float | int | None]:
    """Candidate minus baseline on identical resamples. For a minimized metric the sign is flipped so a
    positive delta always means the candidate is better."""
    sign = 1.0 if DIRECTION[name] == "maximize" else -1.0
    point_c, point_b = compute(name, y, p_candidate), compute(name, y, p_baseline)
    point = None if point_c is None or point_b is None else sign * (point_c - point_b)
    deltas = []
    for idx in resamples:
        a, b = compute(name, y[idx], p_candidate[idx]), compute(name, y[idx], p_baseline[idx])
        if a is not None and b is not None:
            deltas.append(sign * (a - b))
    if len(deltas) < max(20, len(resamples) // 2):
        return {"delta": point, "ci_low": None, "ci_high": None, "p_better": None, "resamples": len(deltas)}
    lo, hi = np.quantile(deltas, [alpha / 2, 1 - alpha / 2])
    return {
        "delta": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_better": float(np.mean(np.array(deltas) > 0)),
        "resamples": len(deltas),
    }


def metric_records(
    y: np.ndarray,
    p: np.ndarray,
    scope: MetricScope,
    *,
    fold: int | None = None,
    resamples: list[np.ndarray] | None = None,
    ci_label: str | None = None,
) -> list[MetricRecord]:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    out = []
    for name in (*REPORTED, "prevalence"):
        value = compute(name, y, p)
        lo = hi = None
        method = None
        note = None
        if value is None:
            note = "undefined: the scored rows contain one class"
        if resamples is not None and name in REPORTED and value is not None:
            lo, hi, used = bootstrap_ci(lambda a, b, n=name: compute(n, a, b), y, p, resamples)
            method = (
                f"{ci_label}; {used} usable resamples; 95% percentile interval" if lo is not None else None
            )
        out.append(
            MetricRecord(
                name=name,
                definition=DEFINITIONS[name],
                value=value,
                scope=scope,
                fold=fold,
                sample_count=int(len(y)),
                positive_count=int(y.sum()),
                ci_low=lo,
                ci_high=hi,
                ci_method=method,
                note=note,
            )
        )
    return out
