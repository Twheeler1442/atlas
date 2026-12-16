"""Data Investigator and Leakage Auditor (deterministic roles).

Both produce typed, evidence-linked findings. A finding is a reason to look, not a verdict: a strong
feature can be legitimate, and the absence of findings does not prove the absence of leakage.

Label-dependent leakage screens run only on the rows outside the protected holdout (scope
``pre_holdout``), so screening never learns anything from holdout labels.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from atlas.contracts import (
    ActionKind,
    Finding,
    LogicalType,
    MissionContract,
    ProposedAction,
    Severity,
    SplitStrategy,
)

from .profile import parse_datetime
from .splits import HOLDOUT, SplitError, assign_roles, labels

AUDITOR_VERSION = "1.0.0"
PROXY_HIGH = 0.90  # univariate ROC AUC (or 1 - AUC) at or above this is near-deterministic
PROXY_MEDIUM = 0.80
OUTCOME_WORDS = re.compile(
    r"(cancel|terminat|churn|close|disconnect|retention|save_desk|winback|exit|outcome)", re.I
)


def _fid(dataset_version_id: str, mission_version_id: str | None, check: str, column: str | None) -> str:
    raw = f"{dataset_version_id}|{mission_version_id}|{check}|{column}"
    return "fnd_" + hashlib.sha256(raw.encode()).hexdigest()[:16]


def _finding(ctx: dict[str, Any], **kw: Any) -> Finding:
    column = kw.get("affected_columns", [None])[0] if kw.get("affected_columns") else None
    return Finding(
        finding_id=_fid(ctx["dataset_version_id"], ctx["mission_version_id"], kw["check"], column),
        dataset_version_id=ctx["dataset_version_id"],
        mission_version_id=ctx["mission_version_id"],
        **kw,
    )


def _columns_by_type(profile: dict[str, Any]) -> dict[str, str]:
    return {c["name"]: c["logical_type"] for c in profile["columns"]}


# ------------------------------------------------------------------ quality


def quality_findings(
    df: pd.DataFrame, profile: dict[str, Any], mission: MissionContract, ctx: dict
) -> list[Finding]:
    out: list[Finding] = []
    ds = profile["dataset"]
    if ds["exact_duplicate_rows"]:
        dup_idx = np.flatnonzero(df.duplicated(keep="first").to_numpy())
        out.append(
            _finding(
                ctx,
                agent_role="data_investigator",
                check="exact_duplicate_rows",
                severity=Severity.MEDIUM,
                summary=f"{ds['exact_duplicate_rows']} rows are exact copies of another row",
                evidence={
                    "count": ds["exact_duplicate_rows"],
                    "fraction": round(ds["exact_duplicate_rows"] / ds["n_rows"], 5),
                    "example_row_indices": dup_idx[:5].tolist(),
                },
                assumptions=["exact copies are ingestion artifacts, not repeated real events"],
                proposed_action=ProposedAction(kind=ActionKind.DEDUPLICATE_ROWS),
                scope="full",
            )
        )
    grain = profile.get("grain", {})
    if grain.get("duplicate_entity_timestamp_rows_not_exact"):
        n = grain["duplicate_entity_timestamp_rows_not_exact"]
        out.append(
            _finding(
                ctx,
                agent_role="data_investigator",
                check="conflicting_entity_timestamp_rows",
                severity=Severity.HIGH,
                summary=f"{n} rows share an entity and prediction date with a different row",
                evidence={"count": n},
                affected_columns=[mission.entity_key, mission.prediction_timestamp],
                proposed_action=ProposedAction(kind=ActionKind.REVIEW),
                scope="full",
            )
        )
    tgt = profile.get("target")
    if tgt:
        if tgt["missing"]:
            out.append(
                _finding(
                    ctx,
                    agent_role="data_investigator",
                    check="target_missing",
                    severity=Severity.MEDIUM,
                    summary=f"{tgt['missing']} rows have no label and will be excluded from every split role",
                    evidence={"count": tgt["missing"]},
                    affected_columns=[mission.target],
                    proposed_action=ProposedAction(kind=ActionKind.REVIEW),
                    scope="full",
                )
            )
        if tgt["n_classes"] < 2:
            out.append(
                _finding(
                    ctx,
                    agent_role="data_investigator",
                    check="single_class_target",
                    severity=Severity.CRITICAL,
                    summary="the target has fewer than two classes; no classifier can be evaluated",
                    evidence={"classes": tgt["classes"]},
                    affected_columns=[mission.target],
                    proposed_action=ProposedAction(kind=ActionKind.REVIEW),
                    scope="full",
                )
            )
        elif tgt["positive_rate"] is not None and tgt["positive_rate"] < 0.10:
            out.append(
                _finding(
                    ctx,
                    agent_role="data_investigator",
                    check="rare_positive_class",
                    severity=Severity.INFO,
                    summary=f"positives are {tgt['positive_rate']:.2%} of rows; accuracy would be misleading, use PR-oriented metrics",
                    evidence={"positive_rate": tgt["positive_rate"], "classes": tgt["classes"]},
                    affected_columns=[mission.target],
                    proposed_action=ProposedAction(kind=ActionKind.NO_ACTION),
                    scope="full",
                )
            )
    types = _columns_by_type(profile)
    pred_ts = parse_datetime(df[mission.prediction_timestamp]) if mission.prediction_timestamp in df else None
    for col in profile["columns"]:
        name = col["name"]
        if name in (mission.target, mission.prediction_timestamp):
            continue
        if col["logical_type"] == LogicalType.CONSTANT:
            out.append(
                _finding(
                    ctx,
                    agent_role="data_investigator",
                    check="constant_column",
                    severity=Severity.LOW,
                    summary=f"{name} has at most one distinct value",
                    evidence={"n_unique": col["n_unique"], "null_fraction": col["null_fraction"]},
                    affected_columns=[name],
                    proposed_action=ProposedAction(kind=ActionKind.EXCLUDE_FEATURE, column=name),
                    scope="full",
                )
            )
        elif col["null_fraction"] and col["null_fraction"] >= 0.02 and types[name] != LogicalType.DATETIME:
            out.append(
                _finding(
                    ctx,
                    agent_role="data_investigator",
                    check="missing_values",
                    severity=Severity.MEDIUM if col["null_fraction"] >= 0.3 else Severity.INFO,
                    summary=f"{name} is missing in {col['null_fraction']:.1%} of rows",
                    evidence={"null_count": col["null_count"], "null_fraction": col["null_fraction"]},
                    affected_columns=[name],
                    assumptions=[
                        "the feature plan imputes from the training fold and adds a missing indicator"
                    ],
                    proposed_action=ProposedAction(kind=ActionKind.NO_ACTION),
                    scope="full",
                )
            )
        if pred_ts is not None and types[name] == LogicalType.DATETIME:
            d = parse_datetime(df[name])
            both = d.notna() & pred_ts.notna()
            after = int((d[both] > pred_ts[both]).sum())
            frac = after / max(int(both.sum()), 1)
            if 0 < frac < 0.5:
                out.append(
                    _finding(
                        ctx,
                        agent_role="data_investigator",
                        check="timestamp_after_prediction_time",
                        severity=Severity.MEDIUM,
                        summary=f"{after} values of {name} are later than {mission.prediction_timestamp}",
                        evidence={
                            "rows_after": after,
                            "fraction_after": round(frac, 6),
                            "rows_compared": int(both.sum()),
                        },
                        affected_columns=[name],
                        assumptions=[
                            "a few late values point to a recording error rather than a post-outcome field"
                        ],
                        proposed_action=ProposedAction(kind=ActionKind.REVIEW),
                        scope="full",
                    )
                )
    return out


# ------------------------------------------------------------------ leakage


def _crossfit_category_auc(x: pd.Series, y: np.ndarray, seed: int) -> float | None:
    """Category -> positive-rate encoding fitted on one half and scored on the other (both ways),
    so a high-cardinality column cannot look predictive just by memorizing levels."""
    keys = x.map(lambda v: "__missing__" if pd.isna(v) else str(v)).to_numpy()
    rng = np.random.default_rng(seed)
    half = rng.random(len(keys)) < 0.5
    scores = np.empty(len(keys))
    prior = y.mean()
    for fit, score in ((half, ~half), (~half, half)):
        rates = pd.Series(y[fit]).groupby(keys[fit]).mean()
        scores[score] = pd.Series(keys[score]).map(rates).fillna(prior).to_numpy()
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, scores))


def _numeric_auc(x: pd.Series, y: np.ndarray) -> float | None:
    v = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
    if np.isnan(v).all() or len(np.unique(y)) < 2:
        return None
    lo = np.nanmin(v) - 1.0
    return float(roc_auc_score(y, np.where(np.isnan(v), lo, v)))


def leakage_findings(
    df: pd.DataFrame, profile: dict[str, Any], mission: MissionContract, ctx: dict
) -> list[Finding]:
    out: list[Finding] = []
    types = _columns_by_type(profile)
    try:
        roles, _ = assign_roles(df, mission)
        screen = (roles != HOLDOUT) & (roles >= 0)
    except SplitError:
        screen = df[mission.target].notna().to_numpy()
    y_all = labels(df, mission)
    ys = y_all[screen].astype(int).to_numpy()
    sub = df.loc[screen]
    pred_ts = parse_datetime(df[mission.prediction_timestamp])

    for name, lt in types.items():
        if name in (mission.target, mission.prediction_timestamp, mission.entity_key):
            continue
        name_hint = bool(OUTCOME_WORDS.search(name))
        evidence: dict[str, Any] = {"screen_rows": int(screen.sum()), "name_suggests_outcome": name_hint}

        if lt == LogicalType.IDENTIFIER:
            out.append(
                _finding(
                    ctx,
                    agent_role="leakage_auditor",
                    check="identifier_as_feature",
                    severity=Severity.MEDIUM,
                    summary=f"{name} looks like an identifier; a model could memorize rows or pick up ordering",
                    evidence={
                        **evidence,
                        "unique_ratio": next(
                            c["unique_ratio"] for c in profile["columns"] if c["name"] == name
                        ),
                    },
                    affected_columns=[name],
                    proposed_action=ProposedAction(kind=ActionKind.EXCLUDE_FEATURE, column=name),
                    scope="full",
                )
            )
            continue

        if lt == LogicalType.DATETIME:
            d = parse_datetime(df[name])
            both = d.notna() & pred_ts.notna()
            after = d[both] > pred_ts[both]
            frac_after = float(after.mean()) if both.any() else 0.0
            nn_auc = None
            if len(np.unique(ys)) == 2:
                nn_auc = float(roc_auc_score(ys, sub[name].notna().to_numpy().astype(int)))
            if frac_after >= 0.5:
                lag = (d[both][after] - pred_ts[both][after]).dt.days
                out.append(
                    _finding(
                        ctx,
                        agent_role="leakage_auditor",
                        check="post_outcome_feature",
                        severity=Severity.CRITICAL,
                        summary=(
                            f"{name} is later than {mission.prediction_timestamp} in {frac_after:.0%} of rows where it is "
                            f"present; it records something that happens after the prediction is made"
                        ),
                        evidence={
                            **evidence,
                            "fraction_after_prediction_time": round(frac_after, 6),
                            "median_lag_days": float(lag.median()) if len(lag) else None,
                            "present_vs_target_roc_auc": round(nn_auc, 6) if nn_auc is not None else None,
                        },
                        affected_columns=[name],
                        assumptions=[f"the value is not known at {mission.prediction_timestamp}"],
                        proposed_action=ProposedAction(kind=ActionKind.EXCLUDE_FEATURE, column=name),
                        scope="pre_holdout",
                    )
                )
            continue

        if lt == LogicalType.TEXT or lt == LogicalType.CONSTANT:
            continue
        if len(np.unique(ys)) < 2:
            continue
        if lt == LogicalType.NUMERIC:
            auc = _numeric_auc(sub[name], ys)
        else:
            auc = _crossfit_category_auc(sub[name], ys, mission.validation.seed)
        if auc is None:
            continue
        strength = max(auc, 1 - auc)
        evidence.update({"univariate_roc_auc": round(auc, 6), "strength": round(strength, 6)})
        if strength >= PROXY_HIGH or (name_hint and strength >= PROXY_MEDIUM):
            sev = Severity.HIGH if strength >= PROXY_HIGH else Severity.MEDIUM
            out.append(
                _finding(
                    ctx,
                    agent_role="leakage_auditor",
                    check="target_proxy",
                    severity=sev,
                    summary=(
                        f"{name} alone separates the classes with ROC AUC {strength:.3f}; confirm it is known at "
                        f"{mission.prediction_timestamp} before using it"
                    ),
                    evidence=evidence,
                    affected_columns=[name],
                    assumptions=["a near-deterministic single feature usually encodes the outcome itself"],
                    proposed_action=ProposedAction(kind=ActionKind.EXCLUDE_FEATURE, column=name),
                    scope="pre_holdout",
                )
            )

    # repeated entities vs the chosen split
    ents = df[mission.entity_key]
    repeated = int((ents.value_counts() > 1).sum())
    if repeated:
        if mission.validation.strategy == SplitStrategy.STRATIFIED_RANDOM:
            out.append(
                _finding(
                    ctx,
                    agent_role="leakage_auditor",
                    check="repeated_entities_random_split",
                    severity=Severity.HIGH,
                    summary=f"{repeated} entities have several rows; a random split puts the same entity in train and holdout",
                    evidence={"repeated_entities": repeated, "strategy": mission.validation.strategy.value},
                    affected_columns=[mission.entity_key],
                    proposed_action=ProposedAction(kind=ActionKind.CHANGE_SPLIT_STRATEGY),
                    scope="full",
                )
            )
        else:
            out.append(
                _finding(
                    ctx,
                    agent_role="leakage_auditor",
                    check="repeated_entities",
                    severity=Severity.INFO,
                    summary=f"{repeated} entities have several rows; the {mission.validation.strategy.value} split handles them by design",
                    evidence={"repeated_entities": repeated, "strategy": mission.validation.strategy.value},
                    affected_columns=[mission.entity_key],
                    assumptions=[
                        "the task predicts for existing entities, so seeing them in earlier windows is legitimate"
                    ],
                    proposed_action=ProposedAction(kind=ActionKind.NO_ACTION),
                    scope="full",
                )
            )
    return out


def split_findings(df: pd.DataFrame, mission: MissionContract, ctx: dict) -> list[Finding]:
    """Fail early, with a repair message, when the chosen split cannot be built from this data."""
    try:
        assign_roles(df, mission)
        return []
    except SplitError as exc:
        repair = (
            f"choose a date column with more distinct dates than {mission.prediction_timestamp}, or switch to a "
            "group split (each ID on one side) or a stratified random split"
            if mission.validation.strategy == SplitStrategy.TEMPORAL
            else "check that the target has both outcomes in enough rows and that the ID column has enough distinct values"
        )
        return [
            _finding(
                ctx,
                agent_role="data_investigator",
                check="split_infeasible",
                severity=Severity.CRITICAL,
                summary=f"the {mission.validation.strategy.value} split cannot be built: {exc}; {repair}",
                evidence={"error": str(exc), "strategy": mission.validation.strategy.value, "repair": repair},
                affected_columns=[mission.prediction_timestamp]
                if mission.validation.strategy == SplitStrategy.TEMPORAL
                else [],
                proposed_action=ProposedAction(kind=ActionKind.REVIEW),
                scope="full",
            )
        ]


def investigate(
    df: pd.DataFrame, profile: dict[str, Any], mission: MissionContract, ctx: dict
) -> list[Finding]:
    return (
        split_findings(df, mission, ctx)
        + quality_findings(df, profile, mission, ctx)
        + leakage_findings(df, profile, mission, ctx)
    )
