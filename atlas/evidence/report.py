"""Technical run report (Markdown). Every number is read from stored metrics or artifacts; the writer
formats, it never computes or invents."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from atlas.metadata import utcnow

if TYPE_CHECKING:
    from atlas.service import Atlas


def _n(v: Any, digits: int = 4) -> str:
    if v is None:
        return "not measured"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def _ci(m: dict[str, Any]) -> str:
    if m.get("ci_low") is None:
        return _n(m.get("value"))
    return f"{_n(m['value'])} ({_n(m['ci_low'])} to {_n(m['ci_high'])})"


def run_report(atlas: Atlas, run_id: str) -> str:
    snap = atlas.run_snapshot(run_id)
    run = snap["run"]
    mv = atlas.mission_version(run["mission_version_id"])
    c = mv["contract"]
    dv = atlas.db.one("SELECT * FROM dataset_versions WHERE id = ?", (c["dataset_version_id"],))
    lines: list[str] = []
    w = lines.append
    w(f"# ATLAS run report: {run_id}")
    w("")
    w(f"Generated {utcnow()} from the run ledger. Data: synthetic unless stated otherwise.")
    w("")
    w("## Mission")
    w("")
    w("| Field | Value |")
    w("|---|---|")
    for k, v in [
        ("Objective", c["objective"]),
        ("Purpose", c.get("purpose") or "not stated"),
        ("Mission version", f"{mv['mission_name']} v{mv['version']} ({mv['id']})"),
        ("Change reason", mv["change_reason"]),
        ("Task", c["task_type"]),
        (
            "Target / entity / prediction time",
            f"{c['target']} / {c['entity_key']} / {c['prediction_timestamp']} (+{c['horizon_days']} days)",
        ),
        ("Excluded features", ", ".join(c["excluded_features"]) or "none"),
        (
            "Validation",
            f"{c['validation']['strategy']}, holdout {c['validation']['holdout_fraction']}, validation {c['validation']['validation_fraction']}, {c['validation']['n_folds']} folds, seed {c['validation']['seed']}",
        ),
        (
            "Primary metric",
            f"{c['metric']['name']} ({c['metric']['direction']}, min improvement {c['metric']['min_improvement']})",
        ),
        ("Autonomy mode", c["autonomy_mode"]),
    ]:
        w(f"| {k} | {v} |")
    w("")
    w("## Data")
    w("")
    w(
        f"Dataset version `{dv['id']}`: {dv['n_rows']} rows x {dv['n_columns']} columns, SHA-256 `{dv['content_hash']}`."
    )
    w("")
    findings = atlas.findings(run["mission_version_id"])
    if findings:
        w("| Severity | Check | Columns | Status | Summary |")
        w("|---|---|---|---|---|")
        for f in findings:
            w(
                f"| {f['severity']} | {f['check']} | {', '.join(f['affected_columns']) or '-'} | {f['status']} | {f['summary']} |"
            )
        w("")
    tasks = {t["name"]: t for t in snap["tasks"]}
    split_task = tasks.get("split")
    if split_task and split_task["result"]:
        split = atlas.db.one("SELECT * FROM splits WHERE id = ?", (split_task["result"]["split_id"],))
        man = atlas.store.get_json(split["manifest_artifact_id"])
        w("## Split")
        w("")
        w(
            f"Strategy `{man['strategy']}`, scope hash `{man['scope_hash'][:16]}`, folds: {man['fold_design']}."
        )
        w("")
        w("| Role | Rows | Positives | Entities | Dates |")
        w("|---|---|---|---|---|")
        for role in ("train", "validation", "holdout"):
            r = man["roles"][role]
            w(
                f"| {role} | {r['rows']} | {r['positives']} | {r['entities']} | {r['first_date']} to {r['last_date']} |"
            )
        w("")
        failed = [ch for ch in man["checks"] if not ch["passed"]]
        w(
            f"Split checks: {len(man['checks']) - len(failed)}/{len(man['checks'])} passed."
            + (
                " Not passed: " + "; ".join(f"{ch['check']} ({ch['detail']})" for ch in failed)
                if failed
                else ""
            )
        )
        w("")
    ev = snap["evaluation"]
    if ev:
        primary = ev["primary_metric"]["name"]
        w("## Validation comparison")
        w("")
        w(
            f"Primary metric `{primary}`: {ev['primary_metric']['definition']}. Intervals: {ev['uncertainty']['method']}, {ev['uncertainty']['resamples']} resamples."
        )
        w("")
        w(
            f"| Trial | Adapter | Params | {primary} (95% CI) | ROC AUC | Brier | Improvement vs baseline (95% CI) | CV mean (sd) |"
        )
        w("|---|---|---|---|---|---|---|---|")
        for r in ev["leaderboard"]:
            d = r.get("vs_baseline")
            delta = (
                "baseline"
                if d is None
                else (
                    f"{_n(d.get('delta'))} ({_n(d.get('ci_low'))} to {_n(d.get('ci_high'))})"
                    if "delta" in d
                    else d.get("error", "")
                )
            )
            cv = r["cv_primary"]
            params = (
                ", ".join(f"{k}={v}" for k, v in r["params"].items() if k != "max_iter" and v is not None)
                or "-"
            )
            w(
                f"| `{r['trial_id']}` | {r['adapter']} | {params} | {_ci(r['validation'][primary])} | {_n(r['validation']['roc_auc']['value'])} | "
                f"{_n(r['validation']['brier']['value'])} | {delta} | {_n(cv['mean'])} ({_n(cv['std'])}) |"
            )
        w("")
        w(
            "Recommendation: "
            + (f"`{ev['recommended_trial_id']}`. " if ev["recommended_trial_id"] else "none. ")
            + " ".join(ev["reasons"])
        )
        w("")
        for cav in ev["caveats"]:
            w(f"- {cav}")
        if ev["ineligible"]:
            w("")
            w("Ineligible: " + "; ".join(json.dumps(i) for i in ev["ineligible"]))
        w("")
    fe = snap["final_evaluation"]
    lock = snap["selection_lock"]
    w("## Locked holdout evaluation")
    w("")
    if lock is None:
        w("The holdout is sealed: no selection has been locked for this run.")
    elif fe is None:
        w(
            f"Selection locked (`{lock['id']}`, protocol `{lock['protocol_hash'][:16]}`); final evaluation not recorded yet."
        )
    else:
        primary = fe["primary_metric"]
        w(
            f"Selection `{lock['trial_id']}` locked by {lock['actor']} with protocol hash `{lock['protocol_hash'][:16]}`; refit on train+validation ({fe['fit_rows']} rows), evaluated once on {fe['holdout_rows']} holdout rows ({fe['holdout_positives']} positives)."
        )
        w("")
        w("| Model | " + " | ".join(["average_precision", "roc_auc", "log_loss", "brier"]) + " |")
        w("|---|---|---|---|---|")
        for role in ("selected", "baseline"):
            w(
                f"| {role} | "
                + " | ".join(_ci(fe[role][m]) for m in ["average_precision", "roc_auc", "log_loss", "brier"])
                + " |"
            )
        d = fe["selected_vs_baseline"]
        w("")
        w(
            f"Paired improvement in {primary} over the baseline on the holdout: {_n(d['delta'])} (95% CI {_n(d['ci_low'])} to {_n(d['ci_high'])})."
        )
        w("")
        w(fe["statement"] + ".")
    w("")
    w("## Limitations")
    w("")
    w(
        "- The dataset is synthetic; nothing here measures real retention outcomes or the effect of any intervention."
    )
    w(
        "- A churn score ranks risk; it does not estimate what a retention offer would change (no causal claim)."
    )
    w(
        "- No operating threshold has been chosen yet; threshold and cost analysis arrive with the Explainability phase."
    )
    w(
        "- Validation metrics carry selection bias across the candidates compared; the locked holdout result is the estimate to quote."
    )
    w("")
    return "\n".join(lines)
