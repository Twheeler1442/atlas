"""`atlas start`: point ATLAS at your own file.

Without column names it only reads the file and suggests which column is the target, the row ID and the
date. With them it registers the file, writes mission contract v1 and runs the investigation, then prints
the next commands with the real IDs filled in. Nothing is trained here: runs stay gated behind the findings.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from atlas.contracts import FindingStatus
from atlas.data_engine.profile import parse_datetime
from atlas.model_advice import CANDIDATES, DEFAULT_SEARCH, MODEL_INFO
from atlas.service import Atlas, CommandRejected

TEMPLATE = Path(__file__).resolve().parent.parent / "config" / "missions" / "telecom_churn_30d.json"
SPLITS = ("temporal", "stratified_random", "group")
METRICS = {
    "average_precision": "maximize",
    "roc_auc": "maximize",
    "log_loss": "minimize",
    "brier": "minimize",
}
_POSITIVE_WORDS = ("1", "true", "yes", "y", "t", "positive", "churned", "churn", "fraud", "default", "won")


def read_file(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise CommandRejected(f"{path} does not exist")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise CommandRejected(f"{path.name}: ATLAS reads .csv or .parquet files")


@dataclass
class Suggestions:
    target: list[str] = field(default_factory=list)
    entity: list[str] = field(default_factory=list)
    date: list[str] = field(default_factory=list)


def _is_date(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return False
    sample = s.dropna().astype(str).head(200)
    return len(sample) > 0 and parse_datetime(sample).notna().mean() >= 0.95


def suggest(df: pd.DataFrame) -> Suggestions:
    out = Suggestions()
    n = len(df)
    for name in df.columns:
        s = df[name]
        nunique = s.dropna().nunique()
        low = name.lower()
        if nunique == 2:
            out.target.append(name)
        id_like = (
            low == "id"
            or low.endswith(("_id", "id", "_key"))
            or (n and nunique / n > 0.5 and s.dtype == object)
        )
        if id_like and not _is_date(s):
            out.entity.append(name)
        if _is_date(s):
            out.date.append(name)
    # names that sound like an outcome first, then later columns (targets usually sit at the end)
    order = {c: i for i, c in enumerate(df.columns)}
    outcome = re.compile(
        r"churn|cancel|target|label|outcome|default|fraud|convert|respon|attrit|survived|left|closed|won|lost|^y$|^is_"
    )
    out.target.sort(key=lambda c: (not outcome.search(c.lower()), -order[c]))
    out.entity.sort(key=lambda c: (not c.lower().endswith("_id"), c))
    return out


def explain_suggestions(df: pd.DataFrame) -> dict[str, Any]:
    """Suggested target, ID and date columns, each with the clues that suggested it, plus a positive-label guess."""
    sug = suggest(df)
    n = len(df)
    outcome = re.compile(
        r"churn|cancel|target|label|outcome|default|fraud|convert|respon|attrit|survived|left|closed|won|lost"
    )

    def why_target(c: str) -> str:
        vals = ", ".join(map(str, df[c].dropna().unique()[:2]))
        bits = [f"exactly two values ({vals})"]
        if outcome.search(c.lower()):
            bits.append("the name sounds like an outcome")
        if list(df.columns).index(c) == len(df.columns) - 1:
            bits.append("it is the last column, where outcomes usually sit")
        return "; ".join(bits)

    def why_id(c: str) -> str:
        k = df[c].nunique()
        per = n / max(k, 1)
        bits = []
        if c.lower().endswith(("_id", "id", "_key")):
            bits.append("the name ends like an ID")
        bits.append(
            f"{k:,} distinct values"
            + (f", about {per:.1f} rows each" if per >= 1.5 else ", nearly one per row")
        )
        return "; ".join(bits)

    def why_date(c: str) -> str:
        d = parse_datetime(df[c])
        return f"parses as dates; {d.dt.normalize().nunique():,} distinct dates from {d.min():%Y-%m-%d} to {d.max():%Y-%m-%d}"

    out: dict[str, Any] = {
        "target": [{"column": c, "why": why_target(c)} for c in sug.target[:4]],
        "id": [{"column": c, "why": why_id(c)} for c in sug.entity[:4]],
        "date": [{"column": c, "why": why_date(c)} for c in sug.date[:4]],
    }
    out["positive_label"] = None
    out["target_values"] = []
    if sug.target:
        t = df[sug.target[0]]
        out["target_values"] = [str(v) for v in t.dropna().unique()[:2]]
        try:
            out["positive_label"] = str(resolve_positive_label(t, None))
        except CommandRejected:
            out["positive_label"] = None
    return out


def column_table(df: pd.DataFrame) -> list[str]:
    rows = [f"  {'column':<28} {'type':<10} {'distinct':>8}  example"]
    for name in df.columns:
        s = df[name]
        ex = s.dropna().head(1)
        rows.append(
            f"  {str(name)[:28]:<28} {str(s.dtype)[:10]:<10} {s.dropna().nunique():>8}  "
            f"{str(ex.iloc[0])[:30] if len(ex) else '(empty)'}"
        )
    return rows


def resolve_positive_label(s: pd.Series, given: str | None) -> int | str:
    values = list(s.dropna().unique())
    if len(values) != 2:
        raise CommandRejected(
            f"target {s.name!r} has {len(values)} distinct values; ATLAS predicts a yes/no outcome, "
            "so the target needs exactly two"
        )
    numeric = pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)
    if given is not None:
        label: int | str = int(float(given)) if numeric else given
        if not any(v == label for v in values):
            raise CommandRejected(f"--positive-label {given!r} is not one of the target's values {values}")
        return label
    for word in _POSITIVE_WORDS:
        for v in values:
            if str(v).strip().lower() == word:
                return int(v) if numeric else str(v)
    raise CommandRejected(
        f"can't tell which value of {s.name!r} counts as the positive outcome ({values}); "
        "pass --positive-label"
    )


def slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9_\-]+", "_", text.lower()).strip("_")
    return (s or "mission")[:64]


def build_contract(
    df: pd.DataFrame,
    *,
    dataset_version_id: str,
    name: str,
    target: str,
    entity: str,
    date: str,
    positive_label: str | None,
    horizon_days: int,
    split: str,
    metric: str,
    exclude: list[str],
    models: list[str] | None = None,
    date_features: bool = True,
) -> dict[str, Any]:
    missing = [c for c in (target, entity, date, *exclude) if c not in df.columns]
    if missing:
        raise CommandRejected(f"not columns in this file: {', '.join(missing)}")
    if len({target, entity, date}) < 3:
        raise CommandRejected("--target, --id and --date must be three different columns")
    if split == "temporal" and parse_datetime(df[date]).notna().mean() < 0.5:
        raise CommandRejected(
            f"{date!r} doesn't parse as dates in most rows; a temporal split needs real dates "
            "(or use --split stratified_random)"
        )
    label = resolve_positive_label(df[target], positive_label)
    c = json.loads(TEMPLATE.read_text())
    c.update(
        mission_id=slug(name),
        dataset_version_id=dataset_version_id,
        objective=f"Predict {target} = {label} for each {entity} at {date}",
        purpose="",
        target=target,
        positive_label=label,
        entity_key=entity,
        prediction_timestamp=date,
        horizon_days=horizon_days,
        excluded_features=exclude,
    )
    c["validation"]["strategy"] = split
    if split == "group":
        c["validation"]["group_key"] = entity
    c["metric"] = {"name": metric, "direction": METRICS[metric], "min_improvement": 0.0}
    unknown = [m for m in (models or []) if m not in CANDIDATES]
    if unknown:
        raise CommandRejected(
            f"unknown model type(s): {', '.join(unknown)}; choose from {', '.join(CANDIDATES)}"
        )
    chosen = [m for m in CANDIDATES if m in (models or CANDIDATES)]
    c["model_families"] = ["prior_baseline", *chosen]
    c["search"] = {m: DEFAULT_SEARCH[m] for m in chosen}
    c["budget"]["max_trials"] = max(
        c["budget"]["max_trials"], 1 + sum(_grid_size(DEFAULT_SEARCH[m]) for m in chosen)
    )
    c["engineer_date_features"] = date_features
    return c


def _grid_size(space: dict[str, list]) -> int:
    n = 1
    for v in space.values():
        n *= len(v)
    return n


def start(
    a: Atlas,
    path: Path,
    *,
    project: str = "my-project",
    name: str | None = None,
    target: str | None = None,
    entity: str | None = None,
    date: str | None = None,
    positive_label: str | None = None,
    horizon_days: int = 30,
    split: str = "temporal",
    metric: str = "average_precision",
    exclude: list[str] | None = None,
    models: list[str] | None = None,
    date_features: bool = True,
    actor: str = "user:cli",
) -> dict[str, Any]:
    """Returns {"mode": "inspect", ...} when columns are missing, else the registered ids and findings."""
    df = read_file(path)
    if not (target and entity and date):
        return {
            "mode": "inspect",
            "rows": len(df),
            "columns": list(df.columns),
            "suggest": suggest(df),
            "df": df,
        }
    pid = a.ensure_project(project)
    # validate against the file before anything is registered
    build_contract(
        df,
        dataset_version_id="pending",
        name=name or path.stem,
        target=target,
        entity=entity,
        date=date,
        positive_label=positive_label,
        horizon_days=horizon_days,
        split=split,
        metric=metric,
        exclude=exclude or [],
        models=models,
        date_features=date_features,
    )
    dv = a.ingest(pid, path.name, path.read_bytes())
    contract = build_contract(
        df,
        dataset_version_id=dv["id"],
        name=name or path.stem,
        target=target,
        entity=entity,
        date=date,
        positive_label=positive_label,
        horizon_days=horizon_days,
        split=split,
        metric=metric,
        exclude=exclude or [],
        models=models,
        date_features=date_features,
    )
    existing = a.db.one(
        "SELECT current_version FROM missions WHERE project_id = ? AND name = ?",
        (pid, contract["mission_id"]),
    )
    if existing:
        contract["version"] = existing["current_version"] + 1
    mv = a.create_mission_version(pid, contract, created_by=actor, reason="initial contract from atlas start")
    inv = a.investigate(mv["id"])
    return {
        "mode": "started",
        "dataset": dv,
        "mission": mv,
        "contract": contract,
        "findings": inv["findings"],
        "advice": a.advise_models(mv["id"]),
        "models_chosen": models is not None,
    }


def print_inspect(path: Path, out: dict[str, Any]) -> None:
    s: Suggestions = out["suggest"]
    print(
        f"{path.name}: {out['rows']} rows, {len(out['columns'])} columns. Nothing has been registered yet.\n"
    )
    print("\n".join(column_table(out["df"])))
    print("\nATLAS needs three columns:")
    print(
        "  --target  the yes/no outcome to predict      suggested: "
        + (", ".join(s.target[:3]) or "none found")
    )
    print(
        "  --id      what each row is about (customer)   suggested: "
        + (", ".join(s.entity[:3]) or "none found")
    )
    print(
        "  --date    when the prediction is made         suggested: "
        + (", ".join(s.date[:3]) or "none found")
    )
    t, e, d = (s.target or ["TARGET"])[0], (s.entity or ["ID"])[0], (s.date or ["DATE"])[0]
    print(f"\nThen run:\n  atlas start {path} --target {t} --id {e} --date {d}")


def print_started(out: dict[str, Any], project: str) -> None:
    dv, mv, c, findings = out["dataset"], out["mission"], out["contract"], out["findings"]
    print(
        f"registered {dv['id']}  {dv['n_rows']} rows x {dv['n_columns']} columns"
        + ("  (same file was already registered)" if dv.get("duplicate_of") else "")
    )
    print(f"mission    {mv['id']}  {c['mission_id']} v{mv['version']}: {c['objective']}")
    print(
        f"           split {c['validation']['strategy']}, metric {c['metric']['name']}, "
        f"date features {'on' if c['engineer_date_features'] else 'off'}, "
        "20% holdout sealed until you lock a selection"
    )
    open_ = [f for f in findings if f["status"] == FindingStatus.OPEN]
    blocking = [f for f in open_ if f["severity"] in ("critical", "high")]
    print(f"\ninvestigation: {len(findings)} findings; {len(blocking)} block training until you decide them")
    for f in findings:
        cols = ",".join(f["affected_columns"]) or "-"
        print(
            f"  {f['finding_id']}  {f['severity']:<8} {f['status']:<9} {f['check']:<32} {cols:<22} {f['summary']}"
        )
        if f["status"] == FindingStatus.OPEN and f["severity"] in ("critical", "high"):
            print(f"      why it matters: {f['explanation']['why']}")
    print(f"  every finding in plain English: atlas explain {mv['id']}")

    print_advice(out["advice"], mv["id"], chosen=out["models_chosen"])
    print(f"  variables the models will use (and how to drop or keep one): atlas variables {mv['id']}")

    print("\nNext:")
    step = 1
    fixable = [
        f for f in open_ if (f.get("proposed_action") or {}).get("kind") not in (None, "review", "no_action")
    ]
    if fixable or blocking:
        print(
            f"  {step}. decide the findings. accepted = apply ATLAS's fix, justified = keep it and say why, "
            "dismissed = the finding is wrong:"
        )
        for f in sorted({x["finding_id"]: x for x in blocking + fixable}.values(), key=findings.index):
            kind = (f.get("proposed_action") or {}).get("kind") or "review"
            print(
                f'     atlas resolve {f["finding_id"]} --status accepted --rationale "..."   '
                f"# {f['severity']}: {kind} {','.join(f['affected_columns'])}"
            )
        print("     info findings are notes; they don't block anything.")
        step += 1
        print(f"  {step}. atlas apply {mv['id']}          # new version with your fixes, checked again")
        step += 1
        target_mv = "latest"
    else:
        target_mv = mv["id"]
    print(f"  {step}. atlas run {target_mv} --approve --work    # trains the models you picked")
    print("     atlas compare latest                       # which model won, and is it really better")
    print("     atlas weights latest                       # what each model relies on")
    print(
        f"  {step + 1}. atlas lock latest --work                   # lock ATLAS's pick, score the sealed holdout once"
    )
    print(f"  {step + 2}. atlas report latest --out reports/{c['mission_id']}.md")
    print("  (`latest` = the newest mission version or run; every command also takes a full id)")
    print(f"\nSee it all in the browser: atlas serve, then open project {project!r}.")


def print_advice(adv: dict[str, Any], mission_version_id: str, chosen: bool = True) -> None:
    print("\nModels. What ATLAS sees in your data:")
    for fact in adv["facts"]:
        print(f"  - {fact}")
    for m in adv["models"]:
        mark = "x" if m["model"] in adv.get("current", []) else " "
        print(f"  [{mark}] {m['title']:<20} {m['fit']:<13} {'; '.join(m['reasons'])}")
    names = ", ".join(MODEL_INFO[m]["title"] for m in adv["recommended"])
    print(f"  ATLAS would try: {names}. {adv['note']}")
    print("  [x] = set to train. " + ("All three by default; to pick:" if not chosen else "To change:"))
    print(f"     atlas models {mission_version_id} --use {' '.join(adv['recommended'])}")
