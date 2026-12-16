"""Model choice: what each model type is, what ATLAS expects to fit this data, and, after a run, whether the
best model is really better than the others or just tied with them.

The advice is a rule-based read of the data (no LLM). It never trains anything; you choose, then the run
measures. The post-run verdict uses the same paired entity bootstrap as the baseline comparison.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from atlas.contracts import MissionContract
from atlas.data_engine.splits import labels

MODEL_INFO: dict[str, dict[str, str]] = {
    "logistic": {
        "title": "Logistic regression",
        "how": "Adds up weighted variables into a probability. One weight per variable.",
        "good_at": "small data, few positives, explaining exactly why a row scored high",
        "weak_at": "curved effects (risk that rises then falls) and interactions it isn't given",
        "speed": "seconds",
    },
    "random_forest": {
        "title": "Random forest",
        "how": "Averages hundreds of decision trees, each trained on a random slice of rows and variables.",
        "good_at": "thresholds and interactions with little tuning; hard to badly overfit",
        "weak_at": "probabilities can be poorly calibrated; slower and larger than the others",
        "speed": "slowest of the three",
    },
    "gradient_boosting": {
        "title": "Gradient boosting",
        "how": "Builds trees one after another, each fixing the previous trees' mistakes.",
        "good_at": "usually the most accurate on tables with thousands of rows or more; curved effects, interactions",
        "weak_at": "can overfit small data; harder to explain than one weight per variable",
        "speed": "fast",
    },
}
CANDIDATES = tuple(MODEL_INFO)

DEFAULT_SEARCH: dict[str, dict[str, list]] = {
    "logistic": {"C": [0.01, 0.1, 1.0, 10.0]},
    "random_forest": {"n_estimators": [200], "min_samples_leaf": [5, 20]},
    "gradient_boosting": {"learning_rate": [0.05, 0.1], "max_iter": [200]},
}


def _curved_signal(df: pd.DataFrame, y: pd.Series, numeric: list[str], seed: int) -> list[dict[str, Any]]:
    """Numeric variables whose positive rate moves a lot across deciles but not in one direction."""
    rng = np.random.default_rng(seed)
    keep = y.notna().to_numpy()
    idx = np.flatnonzero(keep)
    if len(idx) > 20000:
        idx = np.sort(rng.choice(idx, 20000, replace=False))
    yy = y.iloc[idx].astype(float).to_numpy()
    base = yy.mean()
    out = []
    if base <= 0 or base >= 1:
        return out
    for col in numeric:
        x = pd.to_numeric(df[col].iloc[idx], errors="coerce").to_numpy()
        ok = ~np.isnan(x)
        if ok.sum() < 200 or np.unique(x[ok]).size < 10:
            continue
        bins = pd.qcut(x[ok], 10, labels=False, duplicates="drop")
        rates = pd.Series(yy[ok]).groupby(bins).mean().to_numpy()
        if len(rates) < 5:
            continue
        spread = (rates.max() - rates.min()) / base
        order = np.arange(len(rates))
        mono = abs(pd.Series(rates).corr(pd.Series(order), method="spearman"))
        if spread > 0.5 and mono < 0.6:
            out.append(
                {
                    "variable": col,
                    "rate_spread_vs_average": round(float(spread), 2),
                    "monotonic": round(float(mono), 2),
                }
            )
    return sorted(out, key=lambda r: -r["rate_spread_vs_average"])


def advise(
    df: pd.DataFrame, profile: dict[str, Any], mission: MissionContract, train_mask: np.ndarray | None = None
) -> dict[str, Any]:
    """Reads outcomes from training rows only (train_mask), so validation and final-test labels cannot steer
    which models get tried."""
    y = labels(df, mission)
    if train_mask is not None:
        y = y.where(train_mask)
    n_rows = int(y.notna().sum())
    n_pos = int((y == 1).sum())
    cols = {c["name"]: c for c in profile["columns"]}
    roles = {mission.target, mission.entity_key, mission.prediction_timestamp, *mission.excluded_features}
    numeric = [n for n, c in cols.items() if c["logical_type"] == "numeric" and n not in roles]
    categorical = [
        n for n, c in cols.items() if c["logical_type"] in ("categorical", "boolean") and n not in roles
    ]
    wide_cats = [n for n in categorical if cols[n]["n_unique"] > 50]
    curved = _curved_signal(df, y, numeric, mission.validation.seed)

    scope = "training rows" if train_mask is not None else "labelled rows"
    facts = [
        f"{n_rows:,} {scope}, {n_pos:,} positives ({n_pos / max(n_rows, 1):.1%})"
        + (
            "; validation and final-test outcomes are held back from this advice"
            if train_mask is not None
            else ""
        ),
        f"{len(numeric)} numeric and {len(categorical)} categorical variables",
    ]
    if curved:
        names = ", ".join(c["variable"] for c in curved[:3])
        facts.append(f"curved effects: risk goes up and down across the range of {names}")
    else:
        facts.append("no strongly curved single-variable effects found")
    if wide_cats:
        facts.append(f"categories with over 50 levels: {', '.join(wide_cats[:3])}")

    score = {"logistic": 0, "random_forest": 0, "gradient_boosting": 0}
    why: dict[str, list[str]] = {k: [] for k in score}
    if n_pos < 200:
        score["logistic"] += 2
        why["logistic"].append(f"only {n_pos} positives: simple models overfit less")
        score["gradient_boosting"] -= 1
        why["gradient_boosting"].append(f"only {n_pos} positives: boosting can memorize them")
    elif n_rows >= 5000:
        score["gradient_boosting"] += 2
        why["gradient_boosting"].append(
            f"{n_rows:,} rows is enough for boosting to beat linear models, typically"
        )
        score["random_forest"] += 1
        why["random_forest"].append("enough rows for trees to find thresholds")
    if curved:
        score["gradient_boosting"] += 1
        score["random_forest"] += 1
        score["logistic"] -= 1
        why["gradient_boosting"].append("handles the curved effects directly")
        why["random_forest"].append("handles the curved effects directly")
        why["logistic"].append("treats every effect as a straight line, so it will miss the curved ones")
    else:
        score["logistic"] += 1
        why["logistic"].append("effects look roughly straight-line, which is what it models")
    if wide_cats:
        score["logistic"] -= 1
        why["logistic"].append("one weight per level of very wide categories spreads thin")
    if n_rows > 200_000:
        score["random_forest"] -= 1
        why["random_forest"].append("slow at this size")
    why["logistic"].append("its weights are the easiest to explain")

    def label(v: int) -> str:
        return "strong fit" if v >= 2 else "worth trying" if v >= 0 else "weak fit"

    models = [
        {"model": k, **MODEL_INFO[k], "score": score[k], "fit": label(score[k]), "reasons": why[k]}
        for k in sorted(score, key=lambda k: -score[k])
    ]
    recommended = [m["model"] for m in models if m["score"] >= 0] or [models[0]["model"]]
    if "logistic" not in recommended:
        recommended.append("logistic")  # always keep an explainable reference
        next(m for m in models if m["model"] == "logistic")["reasons"].append(
            "worth keeping as the explainable reference even if a tree model wins"
        )
    return {
        "facts": facts,
        "curved_variables": curved,
        "models": models,
        "recommended": [m for m in CANDIDATES if m in recommended],
        "note": "This is a read of the training rows, not a result. Train the ones you want; the run decides.",
        "label_scope": "training rows only"
        if train_mask is not None
        else "all labelled rows (split not available)",
    }


def choice_verdict(evaluation: dict[str, Any], paired: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Best trial of each model type, and whether the overall best is really ahead of each other type.

    ``paired`` maps the other type's best trial id to paired_delta(best, other) on identical resamples."""
    board = [r for r in evaluation["leaderboard"] if r["trial_id"] != evaluation.get("baseline_trial_id")]
    primary = evaluation["primary_metric"]["name"]
    by_type: dict[str, dict[str, Any]] = {}
    for r in board:  # leaderboard is already sorted best first
        by_type.setdefault(r["adapter"], r)
    if not by_type:
        return {"summary": "no models besides the baseline were trained", "types": []}
    best = next(iter(by_type.values()))
    recommended = evaluation.get("recommended_trial_id")
    types = []
    ties = []
    for adapter, r in by_type.items():
        entry = {
            "model": adapter,
            "title": MODEL_INFO.get(adapter, {}).get("title", adapter),
            "trial_id": r["trial_id"],
            "value": r["validation"][primary]["value"],
            "vs_baseline": r.get("vs_baseline"),
        }
        if r["trial_id"] != best["trial_id"]:
            d = paired.get(r["trial_id"]) or {}
            entry["best_minus_this"] = d
            if d.get("ci_low") is not None and d["ci_low"] > 0:
                entry["verdict"] = "the best model is clearly ahead"
            elif d.get("ci_low") is not None:
                entry["verdict"] = "statistically tied with the best"
                ties.append(entry["title"])
            else:
                entry["verdict"] = "no usable interval"
        else:
            entry["verdict"] = (
                "best on validation" if recommended else "highest score, but did not beat the baseline"
            )
        types.append(entry)
    title = MODEL_INFO.get(best["adapter"], {}).get("title", best["adapter"])
    if not recommended:
        vb = best.get("vs_baseline") or {}
        gap = (
            f" Its gain over the baseline was {vb['delta']:+.4f} (95% interval {vb['ci_low']:+.4f} to {vb['ci_high']:+.4f})."
            if vb.get("ci_low") is not None
            else ""
        )
        return {
            "summary": f"No model beat the baseline by enough to recommend one.{gap} The useful result is that "
            "these inputs did not predict the outcome better than the base rate; save that finding rather than "
            "locking a model.",
            "primary_metric": primary,
            "types": types,
            "recommended": None,
        }
    if len(types) == 1:
        summary = f"{title} was the only model type trained."
    elif ties:
        summary = (
            f"{title} scored highest, but {', '.join(ties)} {'is' if len(ties) == 1 else 'are'} statistically tied "
            "with it. Pick on other grounds: logistic regression if you need to explain each score, "
            "the faster model if speed matters."
        )
    else:
        summary = f"{title} is clearly ahead of every other model type on validation."
    return {"summary": summary, "primary_metric": primary, "types": types, "recommended": recommended}
