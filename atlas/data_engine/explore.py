"""Read-only views of a dataset version for the command center: paged rows and per-column summaries.

Dataset versions are immutable, so callers may cache these freely. Each histogram bar also carries the
positive-outcome rate of its rows when a mission is given, which is the quickest way to see where the
outcome concentrates.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from atlas.contracts import LogicalType, MissionContract
from atlas.data_engine.profile import infer_logical_type, parse_datetime
from atlas.data_engine.splits import labels

MAX_PAGE = 200


def _records(frame: pd.DataFrame) -> list[list[Any]]:
    return json.loads(frame.to_json(orient="values", date_format="iso"))


def rows(
    df: pd.DataFrame,
    *,
    offset: int = 0,
    limit: int = 50,
    sort: str | None = None,
    desc: bool = False,
    q: str | None = None,
    column: str | None = None,
) -> dict[str, Any]:
    view = df
    if q:
        needle = q.lower()
        cols = [column] if column in df.columns else list(df.columns)
        mask = np.zeros(len(df), dtype=bool)
        for c in cols:
            mask |= df[c].astype(str).str.lower().str.contains(needle, regex=False, na=False).to_numpy()
        view = view[mask]
    if sort in df.columns:
        view = view.sort_values(sort, ascending=not desc, kind="mergesort", na_position="last")
    limit = max(1, min(int(limit), MAX_PAGE))
    offset = max(0, int(offset))
    page = view.iloc[offset : offset + limit]
    return {
        "total": int(len(view)),
        "offset": offset,
        "limit": limit,
        "columns": [str(c) for c in df.columns],
        "row_numbers": [int(i) for i in page.index],
        "rows": _records(page),
    }


def _rate(y: pd.Series | None, mask: np.ndarray) -> float | None:
    if y is None:
        return None
    sel = y[mask].dropna()
    return float(sel.mean()) if len(sel) else None


def column_summaries(df: pd.DataFrame, mission: MissionContract | None = None) -> dict[str, Any]:
    y = labels(df, mission).astype("Float64") if mission and mission.target in df.columns else None
    base = float(y.dropna().mean()) if y is not None and y.notna().any() else None
    roles = {}
    if mission:
        roles = {mission.target: "target", mission.entity_key: "id", mission.prediction_timestamp: "date"}
        roles.update({c: "excluded" for c in mission.excluded_features})
    out = []
    for name in df.columns:
        s = df[name]
        lt = infer_logical_type(s, name)
        non_null = s.dropna()
        col: dict[str, Any] = {
            "name": str(name),
            "type": lt.value,
            "role": roles.get(name, "feature"),
            "missing": int(s.isna().sum()),
            "missing_pct": float(s.isna().mean()),
            "distinct": int(non_null.nunique()),
        }
        bars: list[dict[str, Any]] = []
        if lt == LogicalType.NUMERIC and pd.api.types.is_numeric_dtype(s):
            x = non_null.astype(float)
            col["stats"] = {
                "min": float(x.min()),
                "median": float(x.median()),
                "mean": float(x.mean()),
                "max": float(x.max()),
                "std": float(x.std()) if len(x) > 1 else None,
            }
            values = s.astype(float).to_numpy()
            ok = ~np.isnan(values)
            if x.nunique() <= 12:
                for v in sorted(x.unique()):
                    m = ok & (values == v)
                    bars.append({"label": f"{v:g}", "count": int(m.sum()), "rate": _rate(y, m)})
            else:
                edges = np.unique(np.quantile(values[ok], np.linspace(0, 1, 11)))
                for i in range(len(edges) - 1):
                    lo, hi = edges[i], edges[i + 1]
                    m = ok & (values >= lo) & ((values < hi) if i < len(edges) - 2 else (values <= hi))
                    bars.append(
                        {"label": f"{lo:.3g} to {hi:.3g}", "count": int(m.sum()), "rate": _rate(y, m)}
                    )
            col["bins"] = "deciles" if x.nunique() > 12 else "values"
        elif lt == LogicalType.DATETIME:
            d = parse_datetime(s)
            col["stats"] = {
                "min": d.min().strftime("%Y-%m-%d") if d.notna().any() else None,
                "max": d.max().strftime("%Y-%m-%d") if d.notna().any() else None,
            }
            months = d.dt.to_period("M")
            for p in sorted(months.dropna().unique())[-24:]:
                m = (months == p).to_numpy()
                bars.append({"label": str(p), "count": int(m.sum()), "rate": _rate(y, m)})
            col["bins"] = "months"
        else:
            vc = non_null.astype(str).value_counts()
            str_vals = s.astype(str).where(s.notna())
            for v, n in vc.head(12).items():
                m = (str_vals == v).to_numpy()
                bars.append({"label": v, "count": int(n), "rate": _rate(y, m)})
            if len(vc) > 12:
                rest = int(vc.iloc[12:].sum())
                bars.append({"label": f"{len(vc) - 12} other values", "count": rest, "rate": None})
            col["bins"] = "top values"
        if col["missing"]:
            m = s.isna().to_numpy()
            bars.append({"label": "(missing)", "count": col["missing"], "rate": _rate(y, m)})
        col["bars"] = bars
        out.append(col)
    return {
        "rows": int(len(df)),
        "columns": out,
        "target": mission.target if mission else None,
        "positive_label": mission.positive_label if mission else None,
        "base_rate": base,
    }
