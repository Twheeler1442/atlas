"""Profiler: typed, full-scope column statistics. Results are numbers, not prose."""

from __future__ import annotations

import re
import warnings
from typing import Any

import numpy as np
import pandas as pd

from atlas.contracts import LogicalType

PROFILER_VERSION = "1.0.0"
_ID_NAME = re.compile(r"(^id$|_id$|^id_|_key$|_number$|_uuid$|^uuid$)", re.IGNORECASE)
_BOOL_VALUES = {"true", "false", "yes", "no", "y", "n", "t", "f", "0", "1"}


def _f(v: Any) -> float | None:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    try:
        out = float(v)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def parse_datetime(s: pd.Series) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(s, errors="coerce", format="mixed")


def infer_logical_type(s: pd.Series, name: str) -> LogicalType:
    non_null = s.dropna()
    n = len(non_null)
    if n == 0 or non_null.nunique() <= 1:
        return LogicalType.CONSTANT
    nunique = non_null.nunique()
    unique_ratio = nunique / n
    if pd.api.types.is_bool_dtype(s):
        return LogicalType.BOOLEAN
    if pd.api.types.is_numeric_dtype(s):
        if _ID_NAME.search(name):
            return LogicalType.IDENTIFIER
        if pd.api.types.is_integer_dtype(s) and unique_ratio >= 0.98 and n >= 50:
            return LogicalType.IDENTIFIER
        if nunique == 2 and set(non_null.unique()) <= {0, 1}:
            return LogicalType.BOOLEAN
        return LogicalType.NUMERIC
    str_vals = non_null.astype(str)
    if nunique == 2 and set(str_vals.str.lower().unique()) <= _BOOL_VALUES:
        return LogicalType.BOOLEAN
    sample = str_vals.iloc[: min(2000, n)]
    if sample.str.contains(r"\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}", regex=True).mean() >= 0.95:
        parsed = parse_datetime(sample)
        if parsed.notna().mean() >= 0.95:
            return LogicalType.DATETIME
    if _ID_NAME.search(name) or (unique_ratio >= 0.98 and n >= 50):
        return LogicalType.IDENTIFIER
    if str_vals.str.len().mean() > 60 and unique_ratio > 0.5:
        return LogicalType.TEXT
    return LogicalType.CATEGORICAL


def profile_column(s: pd.Series, name: str) -> dict[str, Any]:
    n = len(s)
    nulls = int(s.isna().sum())
    non_null = s.dropna()
    nunique = int(non_null.nunique())
    lt = infer_logical_type(s, name)
    col: dict[str, Any] = {
        "name": name,
        "physical_type": str(s.dtype),
        "logical_type": lt.value,
        "null_count": nulls,
        "null_fraction": round(nulls / n, 6) if n else None,
        "n_unique": nunique,
        "unique_ratio": round(nunique / len(non_null), 6) if len(non_null) else None,
    }
    if lt in (LogicalType.NUMERIC, LogicalType.IDENTIFIER) and pd.api.types.is_numeric_dtype(s):
        x = non_null.astype(float)
        q = x.quantile([0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]).to_numpy()
        iqr = q[5] - q[3]
        outliers = int(((x < q[3] - 3 * iqr) | (x > q[5] + 3 * iqr)).sum()) if iqr > 0 else 0
        col["numeric"] = {
            "min": _f(q[0]),
            "p01": _f(q[1]),
            "p05": _f(q[2]),
            "p25": _f(q[3]),
            "median": _f(q[4]),
            "p75": _f(q[5]),
            "p95": _f(q[6]),
            "p99": _f(q[7]),
            "max": _f(q[8]),
            "mean": _f(x.mean()),
            "std": _f(x.std(ddof=1)) if len(x) > 1 else None,
            "outliers_3iqr": outliers,
        }
    if lt in (LogicalType.CATEGORICAL, LogicalType.BOOLEAN):
        vc = non_null.astype(str).value_counts()
        col["categorical"] = {
            "top": [{"value": str(k), "count": int(v)} for k, v in vc.head(10).items()],
            "rare_levels_lt_1pct": int((vc / max(len(non_null), 1) < 0.01).sum()),
        }
    if lt == LogicalType.DATETIME:
        d = parse_datetime(non_null)
        col["datetime"] = {
            "min": d.min().strftime("%Y-%m-%d") if d.notna().any() else None,
            "max": d.max().strftime("%Y-%m-%d") if d.notna().any() else None,
            "distinct_dates": int(d.dt.normalize().nunique()),
            "unparseable": int(d.isna().sum()),
            "timezone_assumption": "naive dates, treated as local calendar days",
        }
    return col


def profile_frame(
    df: pd.DataFrame,
    *,
    target: str | None = None,
    entity_key: str | None = None,
    prediction_timestamp: str | None = None,
    positive_label: int | str = 1,
) -> dict[str, Any]:
    dup_mask = df.duplicated(keep="first")
    out: dict[str, Any] = {
        "profiler_version": PROFILER_VERSION,
        "scope": "full",
        "sample_size": len(df),
        "dataset": {
            "n_rows": len(df),
            "n_columns": df.shape[1],
            "exact_duplicate_rows": int(dup_mask.sum()),
            "memory_bytes": int(df.memory_usage(deep=True).sum()),
        },
        "columns": [profile_column(df[c], c) for c in df.columns],
    }
    if target and target in df.columns:
        y = df[target]
        vc = y.dropna().value_counts()
        out["target"] = {
            "name": target,
            "missing": int(y.isna().sum()),
            "classes": {str(k): int(v) for k, v in vc.items()},
            "n_classes": int(len(vc)),
            "positive_rate": _f((y == positive_label).mean()) if len(vc) else None,
        }
    if entity_key and prediction_timestamp and {entity_key, prediction_timestamp} <= set(df.columns):
        key_dups = df.duplicated(subset=[entity_key, prediction_timestamp], keep="first")
        out["grain"] = {
            "entity_key": entity_key,
            "prediction_timestamp": prediction_timestamp,
            "entities": int(df[entity_key].nunique()),
            "rows_per_entity_mean": _f(len(df) / max(df[entity_key].nunique(), 1)),
            "duplicate_entity_timestamp_rows": int(key_dups.sum()),
            "duplicate_entity_timestamp_rows_not_exact": int((key_dups & ~dup_mask).sum()),
            "distinct_timestamps": int(df[prediction_timestamp].nunique()),
        }
    return out
