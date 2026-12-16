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
    roles: np.ndarray | None = None,
    masked_roles: tuple[int, ...] = (),
    target: str | None = None,
    filter_column: str | None = None,
    filter_value: str | None = None,
    filter_min: float | None = None,
    filter_max: float | None = None,
    filter_max_inclusive: bool = True,
    role: str | None = None,
) -> dict[str, Any]:
    """Masked outcomes are replaced before searching or sorting, so neither can reveal them."""
    from atlas.data_engine.splits import ROLE_LABELS

    view = df
    role_col = None
    if roles is not None:
        role_col = pd.Series([ROLE_LABELS[int(r)] for r in roles], index=df.index)
        if target in df.columns and masked_roles:
            hide = np.isin(roles, masked_roles)
            if hide.any():
                view = df.copy()
                view[target] = view[target].astype(object).where(~hide, "(sealed)")
    if role and role_col is not None:
        view = view[(role_col == role).to_numpy()]
    if filter_column in df.columns:
        s = view[filter_column]
        if filter_value == "(missing)":
            keep = s.isna()
        elif filter_value is not None:
            keep = s.astype(str) == filter_value
        else:
            num = pd.to_numeric(s, errors="coerce")
            keep = pd.Series(True, index=s.index)
            if filter_min is not None:
                keep &= num >= filter_min
            if filter_max is not None:
                keep &= (num <= filter_max) if filter_max_inclusive else (num < filter_max)
        view = view[keep.to_numpy()]
    if q:
        needle = q.lower()
        cols = [column] if column in df.columns else list(df.columns)
        mask = np.zeros(len(view), dtype=bool)
        for c in cols:
            mask |= view[c].astype(str).str.lower().str.contains(needle, regex=False, na=False).to_numpy()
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
        "roles": [role_col[i] for i in page.index] if role_col is not None else None,
        "rows": _records(page),
    }


def _rate(y: pd.Series | None, mask: np.ndarray) -> dict[str, Any]:
    if y is None:
        return {"rate": None, "labelled": 0, "positives": 0}
    sel = y[mask].dropna()
    return {
        "rate": float(sel.mean()) if len(sel) else None,
        "labelled": int(len(sel)),
        "positives": int(sel.sum()) if len(sel) else 0,
    }


def column_summaries(
    df: pd.DataFrame, mission: MissionContract | None = None, train_mask: np.ndarray | None = None
) -> dict[str, Any]:
    """Row counts use every row; outcome rates use training rows only when train_mask is given."""
    y = labels(df, mission).astype("Float64") if mission and mission.target in df.columns else None
    if y is not None and train_mask is not None:
        y = y.where(train_mask)
    base = float(y.dropna().mean()) if y is not None and y.notna().any() else None
    roles = {}
    if mission:
        roles = {mission.target: "target", mission.entity_key: "id", mission.prediction_timestamp: "date"}
        roles.update({c: "excluded" for c in mission.excluded_features})
    out = []
    for name in df.columns:
        s = df[name]
        yy = y
        if mission and name == mission.target and train_mask is not None:
            # the outcome column's own counts would reveal validation and final-test labels
            s = s[train_mask].reset_index(drop=True)
            yy = y[train_mask].reset_index(drop=True)
        lt = infer_logical_type(df[name], name)
        non_null = s.dropna()
        col: dict[str, Any] = {
            "scope": "training rows only"
            if mission and name == mission.target and train_mask is not None
            else "all rows",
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
                uniq = sorted(x.unique())
                for j, v in enumerate(uniq):
                    rest = ok & (values >= v)
                    # pool the tail once it holds under 5% of rows, so tiny groups don't show wild rates
                    if j >= 2 and j < len(uniq) - 1 and rest.sum() < 0.05 * ok.sum():
                        bars.append(
                            {
                                "label": f"{v:g} or more",
                                "count": int(rest.sum()),
                                "min": float(v),
                                "max": float(uniq[-1]),
                                "max_inclusive": True,
                                **_rate(yy, rest),
                            }
                        )
                        break
                    m = ok & (values == v)
                    bars.append(
                        {
                            "label": f"{v:g}",
                            "count": int(m.sum()),
                            "min": float(v),
                            "max": float(v),
                            "max_inclusive": True,
                            **_rate(yy, m),
                        }
                    )
            else:
                edges = np.unique(np.quantile(values[ok], np.linspace(0, 1, 11)))
                for i in range(len(edges) - 1):
                    lo, hi = edges[i], edges[i + 1]
                    m = ok & (values >= lo) & ((values < hi) if i < len(edges) - 2 else (values <= hi))
                    bars.append(
                        {
                            "label": f"{lo:.3g} to {hi:.3g}",
                            "count": int(m.sum()),
                            "min": float(lo),
                            "max": float(hi),
                            "max_inclusive": i == len(edges) - 2,
                            **_rate(yy, m),
                        }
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
                bars.append({"label": str(p), "count": int(m.sum()), **_rate(yy, m)})
            col["bins"] = "months"
        else:
            vc = non_null.astype(str).value_counts()
            str_vals = s.astype(str).where(s.notna())
            for v, n in vc.head(12).items():
                m = (str_vals == v).to_numpy()
                bars.append({"label": v, "count": int(n), **_rate(yy, m)})
            if len(vc) > 12:
                rest = int(vc.iloc[12:].sum())
                bars.append(
                    {
                        "label": f"{len(vc) - 12} other values",
                        "count": rest,
                        "rate": None,
                        "labelled": 0,
                        "positives": 0,
                    }
                )
            col["bins"] = "top values"
        if col["missing"]:
            m = s.isna().to_numpy()
            bars.append({"label": "(missing)", "count": col["missing"], **_rate(yy, m)})
        col["bars"] = bars
        out.append(col)
    return {
        "rows": int(len(df)),
        "columns": out,
        "target": mission.target if mission else None,
        "positive_label": mission.positive_label if mission else None,
        "base_rate": base,
        "rate_scope": "training rows only" if train_mask is not None else "all labelled rows",
        "training_rows": int(train_mask.sum()) if train_mask is not None else None,
        "training_positives": int((y == 1).sum()) if y is not None else None,
    }
