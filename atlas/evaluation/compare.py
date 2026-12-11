"""Model comparison: eligibility first, then ranking, then a recommendation the evidence can support.

A candidate is recommended only if its paired improvement over the baseline on the primary metric has a
95% interval whose lower bound clears the mission's minimum improvement. "No candidate demonstrated
sufficient improvement" is a legitimate result.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from atlas.contracts import MissionContract
from atlas.metadata import Database

from .metrics import DEFINITIONS, DIRECTION, GroupBootstrap, paired_delta

COMPARE_VERSION = "1.0.0"


def eligibility(db: Database, run_id: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    trials = db.all(
        "SELECT * FROM trials WHERE run_id = ? AND reproduces_trial_id IS NULL ORDER BY created_at", (run_id,)
    )
    tasks = {
        r["name"]: r for r in db.all("SELECT * FROM tasks WHERE run_id = ? AND kind = 'trial'", (run_id,))
    }
    eligible, ineligible = [], []
    reference = None
    for t in trials:
        if t["status"] != "succeeded":
            ineligible.append({"trial_id": t["id"], "reason": f"status {t['status']}"})
            continue
        key = (t["split_id"], t["feature_plan_hash"])
        reference = reference or key
        if key != reference:
            ineligible.append(
                {"trial_id": t["id"], "reason": "different split or feature plan; not comparable"}
            )
            continue
        eligible.append(dict(t))
    seen = {t["task_id"] for t in trials}
    for name, task in tasks.items():
        if task["id"] not in seen:
            ineligible.append(
                {
                    "task": name,
                    "reason": f"no committed trial (task {task['state']}: {task['error'] or ''})".strip(),
                }
            )
    return eligible, ineligible


def compare(
    *,
    mission: MissionContract,
    eligible: list[dict[str, Any]],
    ineligible: list[dict[str, Any]],
    metrics_by_trial: dict[str, list[dict[str, Any]]],
    predictions: dict[str, dict[str, np.ndarray]],
    n_resamples: int,
) -> dict[str, Any]:
    primary = mission.metric.name
    baseline = next((t for t in eligible if t["adapter"] == "prior_baseline"), None)
    rows = []
    for t in eligible:
        val = {m["name"]: m for m in metrics_by_trial[t["id"]] if m["scope"] == "validation"}
        cv = [
            m["value"] for m in metrics_by_trial[t["id"]] if m["scope"] == "cv_fold" and m["name"] == primary
        ]
        cv_vals = [v for v in cv if v is not None]
        rows.append(
            {
                "trial_id": t["id"],
                "adapter": t["adapter"],
                "params": json.loads(t["params_json"]),
                "validation": {
                    k: {"value": v["value"], "ci_low": v["ci_low"], "ci_high": v["ci_high"]}
                    for k, v in val.items()
                },
                "cv_primary": {
                    "folds": cv,
                    "mean": float(np.mean(cv_vals)) if cv_vals else None,
                    "std": float(np.std(cv_vals, ddof=1)) if len(cv_vals) > 1 else None,
                    "note": "expanding-window folds overlap in training data; their spread describes stability, not independent replicates",
                },
                "duration_s": t["duration_s"],
            }
        )
    maximize = DIRECTION[primary] == "maximize"
    missing = -np.inf if maximize else np.inf
    rows.sort(
        key=lambda r: (
            r["validation"][primary]["value"] if r["validation"][primary]["value"] is not None else missing
        ),
        reverse=maximize,
    )

    recommended = None
    reasons: list[str] = []
    if baseline is None:
        reasons.append("no eligible baseline trial; candidates cannot be judged")
    else:
        bp = predictions[baseline["id"]]
        boot = GroupBootstrap(bp["groups"], n_resamples=n_resamples, seed=mission.validation.seed)
        resamples = boot.indices()
        for r in rows:
            if r["trial_id"] == baseline["id"]:
                r["vs_baseline"] = None
                continue
            cp = predictions[r["trial_id"]]
            if not np.array_equal(cp["row"], bp["row"]):
                r["vs_baseline"] = {"error": "validation rows differ from the baseline's; not comparable"}
                continue
            r["vs_baseline"] = paired_delta(primary, bp["y"], cp["p"], bp["p"], resamples)
        best = next((r for r in rows if r["trial_id"] != baseline["id"]), None)
        if best is None:
            reasons.append("no eligible candidate besides the baseline")
        else:
            d = best["vs_baseline"] or {}
            lo = d.get("ci_low")
            if lo is None:
                reasons.append("the improvement over the baseline has no usable interval")
            elif lo > mission.metric.min_improvement:
                recommended = best["trial_id"]
                reasons.append(
                    f"{best['adapter']} has the best validation {primary}; its paired improvement over the baseline "
                    f"is {d['delta']:.4f} (95% interval {lo:.4f} to {d['ci_high']:.4f}), above the required "
                    f"{mission.metric.min_improvement}"
                )
            else:
                reasons.append(
                    f"the best candidate's improvement interval ({lo:.4f} to {d['ci_high']:.4f}) does not clear the "
                    f"required {mission.metric.min_improvement}; no candidate demonstrated sufficient improvement"
                )
    n_candidates = sum(1 for r in rows if baseline is None or r["trial_id"] != baseline["id"])
    return {
        "compare_version": COMPARE_VERSION,
        "primary_metric": {
            "name": primary,
            "direction": DIRECTION[primary],
            "definition": DEFINITIONS[primary],
        },
        "scope": "validation",
        "baseline_trial_id": baseline["id"] if baseline else None,
        "leaderboard": rows,
        "ineligible": ineligible,
        "recommended_trial_id": recommended,
        "reasons": reasons,
        "uncertainty": {
            "method": "paired entity bootstrap on the validation window (same resamples for every candidate)",
            "resamples": n_resamples,
            "unit": mission.entity_key,
        },
        "caveats": [
            f"{n_candidates} candidates were compared on the same validation window; picking the best introduces "
            "selection bias, which the locked holdout evaluation is there to correct",
            "validation metrics are not a final estimate; the holdout stays sealed until a selection is locked",
        ],
    }
