"""What each trained model relies on, recorded with the trial so it reproduces with it.

- coefficients: logistic regression weights on the transformed features (numeric ones are standardized,
  so a weight is the change in log-odds per standard deviation; category levels are centred per variable)
- tree_importance: impurity-based importance of transformed features (random forest only)
- permutation: for every input variable, how much the primary metric drops on validation rows when that
  one variable is shuffled. Model-agnostic, so it compares like for like across model types.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from atlas.evaluation.metrics import DIRECTION, compute
from atlas.feature_engine import FeaturePlan

WEIGHTS_VERSION = "1.0.0"
MAX_ROWS = 3000
N_REPEATS = 3


def _feature_names(pipe: Pipeline) -> list[str]:
    return [str(n) for n in pipe.named_steps["features"].get_feature_names_out()]


def _source_variable(feature: str, plan: FeaturePlan) -> str:
    """Map a transformed feature name (numeric__x, categorical__plan_gold, dates__days_since_d) back to its input."""
    body = feature.split("__", 1)[-1]
    if body.startswith("missingindicator_"):
        body = body[len("missingindicator_") :]
    for d in plan.derived:
        if body == d.name:
            return d.name
    for col in sorted(plan.categorical, key=len, reverse=True):
        if body == col or body.startswith(f"{col}_"):
            return col
    return body


def model_weights(
    pipe: Pipeline,
    adapter: str,
    plan: FeaturePlan,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    metric: str,
    seed: int,
) -> dict[str, Any]:
    if adapter == "prior_baseline":
        return {"weights_version": WEIGHTS_VERSION, "note": "the baseline uses no variables"}
    model = pipe.named_steps["model"]
    names = _feature_names(pipe)
    out: dict[str, Any] = {"weights_version": WEIGHTS_VERSION, "metric": metric}

    if hasattr(model, "coef_"):
        coef = np.asarray(model.coef_).ravel().copy()
        intercept = float(np.asarray(model.intercept_).ravel()[0])
        # Each row has exactly one level of each categorical set, so adding a constant to every level of one
        # variable and subtracting it from the intercept leaves every prediction unchanged. Centering the levels
        # makes each weight read as "this level versus the variable's average level".
        cat_groups: dict[str, list[int]] = {}
        for i, n in enumerate(names):
            if n.startswith("categorical__"):
                cat_groups.setdefault(_source_variable(n, plan), []).append(i)
        for idxs in cat_groups.values():
            shift = float(coef[idxs].mean())
            coef[idxs] -= shift
            intercept += shift
        rows = [
            {
                "feature": n,
                "variable": _source_variable(n, plan),
                "weight": float(w),
                "odds_ratio": float(np.exp(w)),
                "direction": "raises" if w > 0 else "lowers" if w < 0 else "none",
            }
            for n, w in zip(names, coef, strict=True)
        ]
        rows.sort(key=lambda r: abs(r["weight"]), reverse=True)
        out["coefficients"] = {
            "intercept": intercept,
            "scale_note": "numeric and date features are standardized: a weight is the change in log-odds per standard "
            "deviation; a category level's weight is relative to that variable's average level",
            "features": rows,
        }
    if hasattr(model, "feature_importances_"):
        imp = np.asarray(model.feature_importances_)
        rows = [
            {"feature": n, "variable": _source_variable(n, plan), "importance": float(v)}
            for n, v in zip(names, imp, strict=True)
        ]
        rows.sort(key=lambda r: r["importance"], reverse=True)
        out["tree_importance"] = {"method": "mean impurity decrease", "features": rows}

    # permutation importance per input variable, on a fixed sample of validation rows
    rng = np.random.default_rng(seed)
    n = len(X_val)
    idx = np.sort(rng.choice(n, size=min(n, MAX_ROWS), replace=False))
    X = X_val.iloc[idx].reset_index(drop=True)
    y = y_val[idx]
    sign = 1.0 if DIRECTION[metric] == "maximize" else -1.0
    base = compute(metric, y, pipe.predict_proba(X)[:, 1])
    variables = [*plan.numeric, *plan.categorical] + [d.source for d in plan.derived]
    label = {d.source: d.name for d in plan.derived}
    perm = []
    if base is not None:
        for col in variables:
            drops = []
            for _ in range(N_REPEATS):
                Xp = X.copy()
                Xp[col] = Xp[col].to_numpy()[rng.permutation(len(Xp))]
                s = compute(metric, y, pipe.predict_proba(Xp)[:, 1])
                if s is not None:
                    drops.append(sign * (base - s))
            if drops:
                perm.append(
                    {
                        "variable": label.get(col, col),
                        "drop_mean": float(np.mean(drops)),
                        "drop_std": float(np.std(drops)),
                    }
                )
        perm.sort(key=lambda r: r["drop_mean"], reverse=True)
    out["permutation"] = {
        "method": f"shuffle one variable, measure the drop in {metric} ({N_REPEATS} repeats)",
        "rows": len(idx),
        "baseline_score": base,
        "variables": perm,
    }
    return out
