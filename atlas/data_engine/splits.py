"""Split manifests: task-appropriate role assignment plus the checks that prove it.

Roles are assigned without looking at labels, except stratified_random which balances classes (it never
looks at feature values). The holdout is stored as a separate artifact that only a final-test task under a
selection lock may open (see atlas.evaluation.holdout).
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd

from atlas.contracts import MissionContract, SplitStrategy
from atlas.metadata import dumps

from .profile import parse_datetime

SPLITTER_VERSION = "1.0.0"
TRAIN, VALIDATION, HOLDOUT, EXCLUDED = 0, 1, 2, -1
ROLE_NAMES = {TRAIN: "train", VALIDATION: "validation", HOLDOUT: "holdout"}
MIN_POSITIVES_PER_ROLE = 30


class SplitError(ValueError):
    pass


def labels(df: pd.DataFrame, mission: MissionContract) -> pd.Series:
    y = df[mission.target]
    return (y == mission.positive_label).astype("Int64").where(y.notna())


def eligible_mask(df: pd.DataFrame, mission: MissionContract) -> tuple[np.ndarray, dict[str, int]]:
    """Rows that can take part: target present and (for temporal) a parseable prediction timestamp."""
    ok = df[mission.target].notna().to_numpy()
    reasons = {"missing_target": int((~ok).sum())}
    if mission.validation.strategy == SplitStrategy.TEMPORAL:
        ts_ok = parse_datetime(df[mission.prediction_timestamp]).notna().to_numpy()
        reasons["unparseable_prediction_timestamp"] = int((ok & ~ts_ok).sum())
        ok = ok & ts_ok
    return ok, reasons


def temporal_cutoffs(dates: pd.Series, mission: MissionContract) -> tuple[list, list, list]:
    """Partition the distinct prediction dates (labels are not consulted)."""
    distinct = sorted(dates.dropna().unique())
    n = len(distinct)
    k_hold = max(1, round(n * mission.validation.holdout_fraction))
    k_val = max(1, round(n * mission.validation.validation_fraction))
    if n - k_hold - k_val < 2:
        raise SplitError(
            f"only {n} distinct prediction dates; a temporal split needs at least {k_hold + k_val + 2}"
        )
    return distinct[: n - k_hold - k_val], distinct[n - k_hold - k_val : n - k_hold], distinct[n - k_hold :]


def assign_roles(
    df: pd.DataFrame, mission: MissionContract
) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
    v = mission.validation
    ok, _ = eligible_mask(df, mission)
    roles = np.full(len(df), EXCLUDED, dtype=int)
    folds: list[dict[str, np.ndarray]] = []
    if v.strategy == SplitStrategy.TEMPORAL:
        dates = parse_datetime(df[mission.prediction_timestamp]).dt.normalize()
        tr, va, ho = temporal_cutoffs(dates[ok], mission)
        roles[ok & dates.isin(tr).to_numpy()] = TRAIN
        roles[ok & dates.isin(va).to_numpy()] = VALIDATION
        roles[ok & dates.isin(ho).to_numpy()] = HOLDOUT
        # expanding-window folds inside the training period: fit on earlier dates, score the next block
        if len(tr) < v.n_folds + 1:
            raise SplitError(f"{len(tr)} training dates cannot form {v.n_folds} expanding-window folds")
        blocks = np.array_split(np.array(tr, dtype="datetime64[ns]"), v.n_folds + 1)
        train_idx = np.flatnonzero(roles == TRAIN)
        train_dates = pd.Index(dates.iloc[train_idx])
        for i in range(1, v.n_folds + 1):
            past = pd.DatetimeIndex(np.concatenate(blocks[:i]))
            nxt = pd.DatetimeIndex(blocks[i])
            folds.append(
                {
                    "fit": train_idx[train_dates.isin(past)],
                    "score": train_idx[train_dates.isin(nxt)],
                }
            )
        return roles, folds

    rng = np.random.default_rng(v.seed)
    if v.strategy == SplitStrategy.GROUP:
        groups = df[v.group_key].astype(str).to_numpy()
        uniq = np.unique(groups[ok])
        perm = rng.permutation(uniq)
        n_hold = max(1, round(len(perm) * v.holdout_fraction))
        n_val = max(1, round(len(perm) * v.validation_fraction))
        hold_g, val_g = set(perm[:n_hold]), set(perm[n_hold : n_hold + n_val])
        for i in np.flatnonzero(ok):
            g = groups[i]
            roles[i] = HOLDOUT if g in hold_g else VALIDATION if g in val_g else TRAIN
        train_idx = np.flatnonzero(roles == TRAIN)
        tg = np.unique(groups[train_idx])
        fold_of = dict(zip(rng.permutation(tg), np.arange(len(tg)) % v.n_folds, strict=True))
        gf = np.array([fold_of[g] for g in groups[train_idx]])
        for k in range(v.n_folds):
            folds.append({"fit": train_idx[gf != k], "score": train_idx[gf == k]})
        return roles, folds

    # stratified random: per class, seeded permutation
    y = labels(df, mission).to_numpy()
    for cls in (0, 1):
        idx = np.flatnonzero(ok & (y == cls))
        idx = rng.permutation(idx)
        n_hold = round(len(idx) * v.holdout_fraction)
        n_val = round(len(idx) * v.validation_fraction)
        roles[idx[:n_hold]] = HOLDOUT
        roles[idx[n_hold : n_hold + n_val]] = VALIDATION
        roles[idx[n_hold + n_val :]] = TRAIN
    train_idx = np.flatnonzero(roles == TRAIN)
    fold_assign = np.empty(len(train_idx), dtype=int)
    for cls in (0, 1):
        pos = np.flatnonzero(y[train_idx] == cls)
        fold_assign[rng.permutation(pos)] = np.arange(len(pos)) % v.n_folds
    for k in range(v.n_folds):
        folds.append({"fit": train_idx[fold_assign != k], "score": train_idx[fold_assign == k]})
    return roles, folds


def scope_hash(dataset_hash: str, mission: MissionContract) -> str:
    v = mission.validation
    scope = {
        "dataset_hash": dataset_hash,
        "splitter_version": SPLITTER_VERSION,
        "strategy": v.strategy.value,
        "seed": v.seed,
        "holdout_fraction": v.holdout_fraction,
        "validation_fraction": v.validation_fraction,
        "n_folds": v.n_folds,
        "group_key": v.group_key,
        "target": mission.target,
        "positive_label": mission.positive_label,
        "entity_key": mission.entity_key,
        "prediction_timestamp": mission.prediction_timestamp,
    }
    return hashlib.sha256(dumps(scope).encode()).hexdigest()


def build_split(df: pd.DataFrame, mission: MissionContract, dataset_hash: str) -> dict[str, Any]:
    """Return {'manifest', 'indices', 'holdout'}. The manifest holds counts and checks only."""
    roles, folds = assign_roles(df, mission)
    _, excluded_reasons = eligible_mask(df, mission)
    y = labels(df, mission)
    ents = df[mission.entity_key].astype(str)
    dates = parse_datetime(df[mission.prediction_timestamp]).dt.normalize()

    per_role: dict[str, Any] = {}
    for code, name in ROLE_NAMES.items():
        m = roles == code
        yr = y[m]
        d = dates[m]
        per_role[name] = {
            "rows": int(m.sum()),
            "positives": int((yr == 1).sum()),
            "negatives": int((yr == 0).sum()),
            "entities": int(ents[m].nunique()),
            "first_date": d.min().strftime("%Y-%m-%d") if m.any() and d.notna().any() else None,
            "last_date": d.max().strftime("%Y-%m-%d") if m.any() and d.notna().any() else None,
        }

    def ent_overlap(a: int, b: int) -> int:
        return len(set(ents[roles == a]) & set(ents[roles == b]))

    row_hash = pd.util.hash_pandas_object(df, index=False).to_numpy()
    tr_hashes = set(row_hash[roles == TRAIN]) | set(row_hash[roles == VALIDATION])
    straddling = int(np.isin(row_hash[roles == HOLDOUT], list(tr_hashes)).sum())

    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: str, blocking: bool = True) -> None:
        checks.append({"check": name, "passed": bool(passed), "blocking": blocking, "detail": detail})

    check("roles_disjoint", True, "each row has exactly one role by construction")
    check(
        "cv_folds_nonempty",
        bool(folds) and all(len(f["fit"]) and len(f["score"]) for f in folds),
        ", ".join(f"fold {k}: fit {len(f['fit'])} / score {len(f['score'])}" for k, f in enumerate(folds)),
    )
    check(
        "every_role_nonempty",
        all(per_role[r]["rows"] > 0 for r in per_role),
        ", ".join(f"{r}={per_role[r]['rows']}" for r in per_role),
    )
    for r in per_role:
        both = per_role[r]["positives"] > 0 and per_role[r]["negatives"] > 0
        check(
            f"{r}_has_both_classes",
            both,
            f"{per_role[r]['positives']} positives, {per_role[r]['negatives']} negatives",
        )
        check(
            f"{r}_min_positives",
            per_role[r]["positives"] >= MIN_POSITIVES_PER_ROLE,
            f"{per_role[r]['positives']} positives (threshold {MIN_POSITIVES_PER_ROLE}); fewer makes metrics unstable",
            blocking=False,
        )
    strategy = mission.validation.strategy
    if strategy == SplitStrategy.TEMPORAL:
        order_ok = (
            per_role["train"]["last_date"] < per_role["validation"]["first_date"]
            and per_role["validation"]["last_date"] < per_role["holdout"]["first_date"]
        )
        check("chronological_order", order_ok, "train < validation < holdout by prediction date")
        horizon_gap = (
            pd.Timestamp(per_role["holdout"]["first_date"])
            - pd.Timestamp(per_role["validation"]["last_date"])
        ).days
        check(
            "label_window_overlap",
            horizon_gap >= mission.horizon_days,
            f"{horizon_gap} days between the last validation snapshot and the first holdout snapshot; labels look "
            f"{mission.horizon_days} days ahead, so a smaller gap means validation labels overlap the holdout period",
            blocking=False,
        )
    if strategy == SplitStrategy.GROUP:
        check(
            "groups_disjoint",
            ent_overlap(TRAIN, HOLDOUT) == 0 and ent_overlap(VALIDATION, HOLDOUT) == 0,
            "no group appears in two roles",
        )
    check(
        "duplicate_rows_across_holdout",
        straddling == 0,
        f"{straddling} holdout rows have an exact copy in train/validation",
        blocking=strategy != SplitStrategy.TEMPORAL,
    )

    manifest = {
        "splitter_version": SPLITTER_VERSION,
        "dataset_hash": dataset_hash,
        "scope_hash": scope_hash(dataset_hash, mission),
        "strategy": strategy.value,
        "seed": mission.validation.seed,
        "fractions": {
            "holdout": mission.validation.holdout_fraction,
            "validation": mission.validation.validation_fraction,
        },
        "n_folds": len(folds),
        "fold_design": {
            SplitStrategy.TEMPORAL: "expanding window inside the training period",
            SplitStrategy.GROUP: "group k-fold inside the training period",
            SplitStrategy.STRATIFIED_RANDOM: "stratified k-fold inside the training period",
        }[strategy],
        "excluded_rows": excluded_reasons,
        "roles": per_role,
        "folds": [{"fit_rows": int(len(f["fit"])), "score_rows": int(len(f["score"]))} for f in folds],
        "entity_overlap": {
            "train_validation": ent_overlap(TRAIN, VALIDATION),
            "train_holdout": ent_overlap(TRAIN, HOLDOUT),
            "validation_holdout": ent_overlap(VALIDATION, HOLDOUT),
            "interpretation": (
                "Repeated subscribers across time windows are expected when predicting churn for existing "
                "subscribers; they would be leakage for a new-subscriber task."
                if strategy == SplitStrategy.TEMPORAL
                else "Must be zero for group splits."
            ),
        },
        "checks": checks,
        "blocking_failures": [c["check"] for c in checks if c["blocking"] and not c["passed"]],
    }
    indices = {
        "train": np.flatnonzero(roles == TRAIN).tolist(),
        "validation": np.flatnonzero(roles == VALIDATION).tolist(),
        "folds": [{"fit": f["fit"].tolist(), "score": f["score"].tolist()} for f in folds],
    }
    holdout = {"holdout": np.flatnonzero(roles == HOLDOUT).tolist()}
    return {"manifest": manifest, "indices": indices, "holdout": holdout, "roles": roles}


ROLE_LABELS = {TRAIN: "train", VALIDATION: "validation", HOLDOUT: "final test", EXCLUDED: "excluded"}


def role_array(df: pd.DataFrame, mission: MissionContract) -> np.ndarray | None:
    """Each row's role under this mission's split, or None when the split cannot be built.
    Deterministic from the data and the contract, so it is known before any run exists."""
    try:
        roles, _ = assign_roles(df, mission)
    except SplitError:
        return None
    return roles
