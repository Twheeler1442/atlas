"""ATLAS command line. Every command goes through atlas.service; nothing here touches state directly."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from atlas.config import load_settings
from atlas.contracts import Disposition, FindingStatus
from atlas.data_engine.synthetic import DATA_DICTIONARY, SyntheticConfig, generate
from atlas.evidence.report import run_report
from atlas.service import Atlas, CommandRejected, IngestionError

TEMPLATE = Path(__file__).resolve().parent.parent / "config" / "missions" / "telecom_churn_30d.json"


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _worker_env(root: Path, environ: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for the worker process. It runs from the repository root, so every storage path is passed as an
    absolute path resolved from the caller's directory; otherwise a worker started from anywhere else would open an
    empty ledger, find no tasks and exit as if the run had finished."""
    base = dict(os.environ if environ is None else environ)
    settings = load_settings(base)
    env = {**base, "PYTHONPATH": str(root) + os.pathsep + base.get("PYTHONPATH", "")}
    env["ATLAS_DATA_ROOT"] = str(Path(settings.data_root).resolve())
    env["ATLAS_ARTIFACT_ROOT"] = str(Path(settings.artifact_root).resolve())
    env["ATLAS_DB_PATH"] = str(Path(settings.db_path).resolve())
    env.setdefault("ATLAS_LOG_LEVEL", "WARNING")
    return env


def _worker(run_id: str | None, inline: bool) -> None:
    if inline:
        from atlas.experiment_engine.worker import Worker

        Worker(Atlas(), worker_id="worker-inline").run_until_idle(run_id)
        return
    cmd = [sys.executable, "-m", "apps.worker.main", "--until-idle"]
    if run_id:
        cmd += ["--run", run_id]
    root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(cmd, cwd=root, env=_worker_env(root))
    if proc.returncode != 0:
        print(f"worker process exited with {proc.returncode}")


# ------------------------------------------------------------------ commands


def _latest_mv(a: Atlas) -> str:
    row = a.db.one("SELECT id FROM mission_versions ORDER BY created_at DESC LIMIT 1")
    if row is None:
        raise CommandRejected("no mission yet; run atlas start first")
    return row["id"]


def _latest_run(a: Atlas) -> str:
    for r in a.db.all("SELECT id, plan_id FROM runs ORDER BY created_at DESC"):
        plan = (
            a.db.one("SELECT config_json FROM plans WHERE id = ?", (r["plan_id"],)) if r["plan_id"] else None
        )
        if not (plan and json.loads(plan["config_json"]).get("purpose") == "reproduction"):
            return r["id"]
    raise CommandRejected("no run yet")


def resolve_ids(args) -> None:
    """Let every command take `latest` instead of a copied id."""
    a = None
    for field, fn in (("mission_version", _latest_mv), ("run", _latest_run)):
        if getattr(args, field, None) == "latest":
            a = a or Atlas()
            setattr(args, field, fn(a))
            print(f"(latest {field.replace('_', ' ')}: {getattr(args, field)})")


def cmd_init(args) -> None:
    a = Atlas()
    print(f"metadata: {a.settings.db_path}\nartifacts: {a.settings.artifact_root}")


def cmd_generate(args) -> None:
    df, manifest = generate(SyntheticConfig(seed=args.seed))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, lineterminator="\n")
    out.with_suffix(".manifest.json").write_text(
        json.dumps({**manifest, "data_dictionary": DATA_DICTIONARY}, indent=2)
    )
    print(f"{len(df)} rows -> {out} (manifest: {out.with_suffix('.manifest.json')})")


def cmd_start(args) -> None:
    from atlas.start import print_inspect, print_started, start

    path = Path(args.path)
    out = start(
        Atlas(),
        path,
        project=args.project,
        name=args.name,
        target=args.target,
        entity=args.id,
        date=args.date,
        positive_label=args.positive_label,
        horizon_days=args.horizon_days,
        split=args.split,
        metric=args.metric,
        exclude=args.exclude,
        models=args.models,
        date_features=not args.no_date_features,
        actor=args.actor,
    )
    if out["mode"] == "inspect":
        print_inspect(path, out)
    else:
        print_started(out, args.project)


def cmd_explain(args) -> None:
    for f in Atlas().findings(args.mission_version):
        e = f["explanation"]
        cols = ", ".join(f["affected_columns"]) or "-"
        print(
            f"\n{f['finding_id']}  {f['severity'].upper()} ({e['severity_meaning']})  status: {f['status']}"
        )
        print(f"  {f['check']} on {cols}: {e['evidence']}")
        print(f"  What it means:  {e['what']}")
        print(f"  Why it matters: {e['why']}")
        print(f"  ATLAS suggests: {e['recommend']}")
        print(f"  The fix:        {e['fix']}")


def cmd_models(args) -> None:
    from atlas.start import print_advice

    a = Atlas()
    if args.use:
        new = a.revise(args.mission_version, actor=args.actor, models=args.use)
        print(f"{new['id']}  v{new['version']}: {new.get('reason', 'models updated')}")
        print(f"next: atlas run {new['id']} --approve --work")
        return
    adv = a.advise_models(args.mission_version)
    print_advice(adv, args.mission_version)
    for m in adv["models"]:
        print(f"\n{m['title']}: {m['how']}")
        print(f"  good at: {m['good_at']}\n  weak at: {m['weak_at']}\n  speed:   {m['speed']}")


def cmd_variables(args) -> None:
    a = Atlas()
    if args.drop or args.keep or args.date_features:
        new = a.revise(
            args.mission_version,
            actor=args.actor,
            drop=args.drop,
            keep=args.keep,
            date_features=None if not args.date_features else args.date_features == "on",
        )
        print(f"{new['id']}  v{new['version']} (investigated)")
        print(f"next: atlas variables {new['id']}   or   atlas run {new['id']} --approve --work")
        return
    v = a.variables(args.mission_version)
    print(f"used ({len(v['used']) + len(v['derived'])}):")
    for c in v["numeric"]:
        print(f"  {c:<32} numeric")
    for c in v["categorical"]:
        print(f"  {c:<32} category")
    for d in v["derived"]:
        print(f"  {d['name']:<32} built by ATLAS: {d['rule']}")
    print(f"  + {v['missing_flags']}")
    print("not used:")
    for c, why in v["dropped"].items():
        print(f"  {c:<32} {why}")
    print(f"date features: {'on' if v['engineer_date_features'] else 'off'}")
    print(f"change: atlas variables {args.mission_version} --drop COL --keep COL --date-features on|off")


def _run_evaluation(a: Atlas, run_id: str) -> dict[str, Any]:
    snap = a.run_snapshot(run_id)
    ev = snap.get("evaluation")
    if not ev:
        raise CommandRejected(f"run {run_id} has no evaluation yet")
    return ev


def cmd_compare(args) -> None:
    a = Atlas()
    ev = _run_evaluation(a, args.run)
    metric = ev["primary_metric"]["name"]
    print(f"validation {metric}, best first (95% interval):")
    for r in ev["leaderboard"]:
        v = r["validation"][metric]
        d = r.get("vs_baseline") or {}
        vs = (
            f"  vs baseline {d['delta']:+.4f} ({d['ci_low']:+.4f} to {d['ci_high']:+.4f})"
            if d.get("ci_low") is not None
            else ""
        )
        print(
            f"  {r['trial_id']}  {r['adapter']:<18} {v['value']:.4f} ({v['ci_low']:.4f} to {v['ci_high']:.4f}){vs}"
        )
    mc = ev.get("model_choice")
    if mc:
        print(f"\n{mc['summary']}")
        for t in mc["types"]:
            d = t.get("best_minus_this") or {}
            gap = (
                f"  best minus this {d['delta']:+.4f} ({d['ci_low']:+.4f} to {d['ci_high']:+.4f})"
                if d.get("ci_low") is not None
                else ""
            )
            print(f"  {t['title']:<20} {t['value']:.4f}  {t['verdict']}{gap}")
    print("\n" + "; ".join(ev["reasons"]))
    print(
        f"lock a model: atlas lock {args.run} --trial <trial id> --work   (default: ATLAS's recommendation)"
    )


def cmd_weights(args) -> None:
    a = Atlas()
    trials = a.db.all(
        "SELECT * FROM trials WHERE run_id = ? AND reproduces_trial_id IS NULL ORDER BY created_at",
        (args.run,),
    )
    if args.trial:
        trials = [t for t in trials if t["id"] == args.trial]
    if not trials:
        raise CommandRejected("no trials found")
    best: dict[str, dict] = {}
    if not args.trial:
        ev = _run_evaluation(a, args.run)
        for r in ev["leaderboard"]:
            best.setdefault(r["adapter"], r)
        trials = [t for t in trials if t["id"] in {r["trial_id"] for r in best.values()}]
    for t in trials:
        w = a.store.get_json(t["manifest_artifact_id"]).get("weights") or {}
        if t["adapter"] == "prior_baseline":
            continue
        print(f"\n{t['adapter']}  {t['id']}  {t['params_json']}")
        if "note" in w:
            continue
        perm = (w.get("permutation") or {}).get("variables", [])[: args.top]
        if perm:
            print(f"  importance: drop in {w['metric']} when the variable is shuffled")
            top = max(abs(p["drop_mean"]) for p in perm) or 1
            for p in perm:
                bar = "#" * max(0, round(20 * p["drop_mean"] / top))
                print(f"    {p['variable']:<30} {p['drop_mean']:+.4f}  {bar}")
        coef = (w.get("coefficients") or {}).get("features", [])[: args.top]
        if coef:
            print(
                "  weights (+ raises the prediction, - lowers it; numbers per standard deviation, categories vs their average level)"
            )
            for c in coef:
                print(
                    f"    {c['feature']:<44} {c['weight']:+.3f}  odds x{c['odds_ratio']:.2f}  {c['direction']}"
                )


def cmd_ingest(args) -> None:
    a = Atlas()
    pid = a.ensure_project(args.project)
    p = Path(args.path)
    dv = a.ingest(pid, p.name, p.read_bytes())
    _print({k: dv[k] for k in ("id", "content_hash", "n_rows", "n_columns", "duplicate_of")})


def cmd_mission(args) -> None:
    a = Atlas()
    pid = a.ensure_project(args.project)
    contract = json.loads(Path(args.template).read_text())
    contract["dataset_version_id"] = args.dataset
    mv = a.create_mission_version(
        pid, contract, created_by=args.actor, reason="initial contract from template"
    )
    print(mv["id"])


def cmd_investigate(args) -> None:
    out = Atlas().investigate(args.mission_version)
    _findings_table(out["findings"])


def _findings_table(findings: list[dict]) -> None:
    for f in findings:
        cols = ",".join(f["affected_columns"]) or "-"
        print(
            f"  {f['finding_id']}  {f['severity']:<8} {f['status']:<9} {f['check']:<34} {cols:<24} {f['summary']}"
        )


def cmd_findings(args) -> None:
    _findings_table(Atlas().findings(args.mission_version))


def cmd_resolve(args) -> None:
    f = Atlas().disposition(
        args.finding, Disposition(status=args.status, actor=args.actor, rationale=args.rationale)
    )
    print(f"{f['finding_id']} -> {f['status']}")


def cmd_apply(args) -> None:
    mv = Atlas().apply_accepted_findings(args.mission_version, actor=args.actor)
    if not mv:
        print("nothing to apply")
        return
    print(f"{mv['id']}  v{mv['version']} created and checked again")
    print("next: atlas run latest --approve --work")


def cmd_run(args) -> None:
    a = Atlas()
    snap = a.start_run(args.mission_version, actor=args.actor, approve_plan=args.approve)
    print(f"{snap['run']['id']} {snap['run']['state']}")
    for r in snap["blocked_reasons"]:
        print(f"  blocked: {r}")
    if args.work and snap["run"]["state"] == "running":
        _worker(snap["run"]["id"], args.inline_worker)
        _status(a, snap["run"]["id"])


def cmd_approve(args) -> None:
    Atlas().approve_plan(args.run, actor=args.actor)
    print("approved")


def cmd_worker(args) -> None:
    _worker(args.run, inline=True)


def _status(a: Atlas, run_id: str) -> None:
    s = a.run_snapshot(run_id)
    print(f"run {run_id}: {s['run']['state']} ({s['run']['outcome'] or '-'})")
    for t in s["tasks"]:
        print(
            f"  {t['name']:<26} {t['state']:<10} attempt {t['attempt']}/{t['max_attempts']} {t['error'] or ''}"
        )


def cmd_status(args) -> None:
    _status(Atlas(), args.run)


def cmd_lock(args) -> None:
    a = Atlas()
    out = a.lock_selection(args.run, actor=args.actor, trial_id=args.trial, rationale=args.rationale or "")
    print(f"locked {out['protocol']['candidate']['trial_id']} (protocol {out['protocol_hash'][:16]})")
    if args.work:
        _worker(args.run, args.inline_worker)
        _status(a, args.run)


def cmd_reproduce(args) -> None:
    a = Atlas()
    run_id = a.reproduce(args.trial, actor=args.actor)
    _worker(run_id, args.inline_worker)
    _print(a.reproduction_result(run_id))


def cmd_report(args) -> None:
    text = run_report(Atlas(), args.run)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
        print(f"report -> {args.out}")
    else:
        print(text)


def cmd_serve(args) -> None:
    import uvicorn

    a = Atlas()
    uvicorn.run("apps.api.main:app", host=a.settings.host, port=a.settings.port, log_level="info")


# ------------------------------------------------------------------ flagship demo


def cmd_demo(args) -> None:
    """The Phase 0-2 slice in one command: synthetic data with planted traps, investigation, a blocked
    run, recorded decisions, a new mission version, a real experiment, a locked holdout and a reproduction."""
    actor = "user:demo"
    a = Atlas()
    t0 = time.perf_counter()

    def step(title: str) -> None:
        print(f"\n== {title}")

    step("1. generate a synthetic subscriber dataset with planted traps")
    df, manifest = generate(SyntheticConfig(seed=args.seed))
    csv = Path(a.settings.data_root) / f"telecom_churn_seed{args.seed}.csv"
    csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv, index=False, lineterminator="\n")
    traps = manifest["planted_traps"]
    print(
        f"{manifest['rows']} rows, {manifest['subscribers']} subscribers, positive rate {manifest['positive_rate']:.2%}"
    )
    print(
        f"planted: post-outcome {traps['post_outcome_feature']['column']}, proxy {traps['target_proxy']['column']}, "
        f"identifier {traps['row_identifier']['column']}, {traps['exact_duplicates']['count']} duplicate rows, "
        f"{traps['future_timestamps']['count']} future timestamps"
    )

    step("2. ingest: fingerprint and register an immutable dataset version")
    pid = a.ensure_project(args.project)
    dv = a.ingest(pid, csv.name, csv.read_bytes(), source_type="synthetic")
    print(
        f"{dv['id']}  sha256 {dv['content_hash'][:16]}  {dv['n_rows']} x {dv['n_columns']}"
        + (" (already registered)" if dv["duplicate_of"] else "")
    )

    step("3. mission contract v1 from the deterministic template (no LLM)")
    contract = json.loads(TEMPLATE.read_text())
    contract["dataset_version_id"] = dv["id"]
    existing = a.db.one(
        "SELECT m.current_version FROM missions m WHERE m.project_id = ? AND m.name = ?",
        (pid, contract["mission_id"]),
    )
    if existing:
        contract["version"] = existing["current_version"] + 1
    mv = a.create_mission_version(pid, contract, created_by=actor, reason="initial contract from template")
    print(f"{mv['id']}  {mv['mission_name']} v{mv['version']}: {contract['objective']}")

    step("4. investigate: profile, quality checks, leakage radar")
    inv = a.investigate(mv["id"])
    _findings_table(inv["findings"])

    step("5. try to start a run before resolving anything")
    blocked = a.start_run(mv["id"], actor=actor, approve_plan=True)
    print(f"run {blocked['run']['id']} -> {blocked['run']['state']}")
    for r in blocked["blocked_reasons"]:
        print(f"  {r}")

    step("6. record decisions (explicit, attributed to the demo user)")
    for f in inv["findings"]:
        if f["status"] != FindingStatus.OPEN:
            continue
        if f["check"] in {
            "post_outcome_feature",
            "target_proxy",
            "identifier_as_feature",
            "exact_duplicate_rows",
        }:
            d = Disposition(
                status="accepted",
                actor=actor,
                rationale=f"apply the recommended {f['proposed_action']['kind']}",
            )
        elif f["check"] == "timestamp_after_prediction_time":
            d = Disposition(
                status="justified",
                actor=actor,
                rationale="raw datetimes are not features in this plan, so the bad values cannot reach a model",
            )
        else:
            continue
        a.disposition(f["finding_id"], d)
        print(f"  {d.status.value:<9} {f['check']} {','.join(f['affected_columns'])}")
    mv2 = a.apply_accepted_findings(mv["id"], actor=actor)
    print(f"mission v{mv2['version']} ({mv2['id']}): {mv2['change_reason']}")

    step("7. re-investigate v2 (new dataset version without duplicates)")
    inv2 = a.investigate(mv2["id"])
    _findings_table(inv2["findings"])

    step("8. start the run: gate passes, plan validated and approved, tasks queued")
    snap = a.start_run(mv2["id"], actor=actor, approve_plan=True)
    run_id = snap["run"]["id"]
    print(f"run {run_id} -> {snap['run']['state']}, {len(snap['tasks'])} tasks")

    step("9. worker executes out of process (split, baseline, 4 logistic trials, evaluation)")
    _worker(run_id, args.inline_worker)
    _status(a, run_id)
    ev = a.evaluation(run_id)
    primary = ev["primary_metric"]["name"]
    print(f"\nleaderboard on the validation window ({primary}, 95% entity-bootstrap CI):")
    for r in ev["leaderboard"]:
        v = r["validation"][primary]
        d = r.get("vs_baseline")
        dtxt = (
            "baseline"
            if d is None
            else f"+{d['delta']:.4f} vs baseline ({d['ci_low']:.4f} to {d['ci_high']:.4f})"
        )
        params = ",".join(f"{k}={x}" for k, x in r["params"].items() if k == "C") or "-"
        print(
            f"  {r['trial_id']}  {r['adapter']:<15} {params:<8} {v['value']:.4f} ({v['ci_low']:.4f} to {v['ci_high']:.4f})  {dtxt}"
        )
    print("recommendation: " + " ".join(ev["reasons"]))

    step("10. the holdout is sealed: a direct read is refused and recorded")
    from atlas.evaluation.holdout import HoldoutAccessDenied, open_holdout

    try:
        open_holdout(a.db, a.store, run_id=run_id, requester_kind="trial", actor="user:demo-curious")
    except HoldoutAccessDenied as exc:
        print(f"denied: {exc}")

    step("11. lock the selection, then evaluate once on the holdout")
    lock = a.lock_selection(run_id, actor=actor)
    print(f"locked {lock['protocol']['candidate']['trial_id']} protocol {lock['protocol_hash'][:16]}")
    _worker(run_id, args.inline_worker)
    fe = a.final_evaluation(run_id)
    s, b, d = fe["selected"][primary], fe["baseline"][primary], fe["selected_vs_baseline"]
    print(
        f"holdout {primary}: selected {s['value']:.4f} ({s['ci_low']:.4f} to {s['ci_high']:.4f}), baseline {b['value']:.4f}; "
        f"improvement {d['delta']:.4f} ({d['ci_low']:.4f} to {d['ci_high']:.4f})"
    )
    print(
        f"holdout ROC AUC {fe['selected']['roc_auc']['value']:.4f}, Brier {fe['selected']['brier']['value']:.4f}"
    )
    try:
        open_holdout(a.db, a.store, run_id=run_id, requester_kind="final_test", actor="user:demo-second-look")
    except HoldoutAccessDenied as exc:
        print(f"second look denied: {exc}")
    print(f"run state: {a.run_snapshot(run_id)['run']['state']}")

    step("12. reproduce the selected trial from its manifest")
    rr = a.reproduce(ev["recommended_trial_id"], actor=actor)
    _worker(rr, args.inline_worker)
    rep = a.reproduction_result(rr)
    print(f"matched: {rep['matched']}  ({', '.join(c['check'] for c in rep['checks'] if c['passed'])})")
    print("environment differences: " + (", ".join(rep["environment_differences"]) or "none"))

    report = Path(args.report_dir) / f"{run_id}.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(run_report(a, run_id))
    print(f"\nreport -> {report}\ntotal {time.perf_counter() - t0:.1f} s")


# ------------------------------------------------------------------ parser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="atlas", description="ATLAS machine learning engineering system (Phases 0-2)"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name: str, fn, help: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help)
        sp.set_defaults(fn=fn)
        sp.add_argument("--actor", default="user:cli")
        return sp

    st = add(
        "start", cmd_start, "use your own CSV or Parquet: suggest columns, or register it and run the checks"
    )
    st.add_argument("path")
    st.add_argument("--target", help="the yes/no outcome column to predict")
    st.add_argument("--id", help="the column that says what each row is about (customer, account)")
    st.add_argument("--date", help="the column that says when each prediction is made")
    st.add_argument("--positive-label", help="which target value counts as yes (guessed for 1/true/yes)")
    st.add_argument("--horizon-days", type=int, default=30, help="how far ahead the outcome is measured")
    st.add_argument("--split", choices=["temporal", "stratified_random", "group"], default="temporal")
    st.add_argument(
        "--metric", choices=["average_precision", "roc_auc", "log_loss", "brier"], default="average_precision"
    )
    st.add_argument("--exclude", nargs="*", default=[], help="columns never to use as features")
    st.add_argument("--name", help="mission name (default: the file name)")
    st.add_argument("--project", default="my-project")
    st.add_argument(
        "--models",
        nargs="+",
        help="model types to train: logistic random_forest gradient_boosting (default: all)",
    )
    st.add_argument(
        "--no-date-features", action="store_true", help="don't build days-since variables from date columns"
    )
    ex = add("explain", cmd_explain, "explain every finding in plain English")
    ex.add_argument("mission_version")
    mo = add("models", cmd_models, "see which models suit your data, or pick them with --use")
    mo.add_argument("mission_version")
    mo.add_argument("--use", nargs="+", help="logistic random_forest gradient_boosting")
    va = add("variables", cmd_variables, "see the variables the models use; drop or keep one")
    va.add_argument("mission_version")
    va.add_argument("--drop", nargs="+")
    va.add_argument("--keep", nargs="+")
    va.add_argument("--date-features", choices=["on", "off"])
    co = add("compare", cmd_compare, "compare trained models: which is best, and is it really better")
    co.add_argument("run")
    we = add("weights", cmd_weights, "what each model relies on: importance and weights")
    we.add_argument("run")
    we.add_argument("--trial", help="one trial (default: the best of each model type)")
    we.add_argument("--top", type=int, default=15)
    add("init", cmd_init, "create the metadata store and artifact directories")
    g = add("generate", cmd_generate, "write the synthetic telecom churn dataset")
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--out", default="datasets/demo/telecom_churn.csv")
    i = add("ingest", cmd_ingest, "register a CSV or Parquet file as an immutable dataset version")
    i.add_argument("path")
    i.add_argument("--project", default="demo")
    m = add("mission", cmd_mission, "create mission contract v1 from a template")
    m.add_argument("--project", default="demo")
    m.add_argument("--dataset", required=True)
    m.add_argument("--template", default=str(TEMPLATE))
    inv = add("investigate", cmd_investigate, "profile the data and run quality and leakage checks")
    inv.add_argument("mission_version")
    f = add("findings", cmd_findings, "list findings for a mission version")
    f.add_argument("mission_version")
    r = add("resolve", cmd_resolve, "record a disposition for a finding")
    r.add_argument("finding")
    r.add_argument("--status", choices=["accepted", "justified", "dismissed"], required=True)
    r.add_argument("--rationale", required=True)
    ap = add("apply", cmd_apply, "create the next mission version from accepted findings")
    ap.add_argument("mission_version")
    run = add("run", cmd_run, "start a run (gated, plan validated)")
    run.add_argument("mission_version")
    run.add_argument("--approve", action="store_true", help="approve the validated plan now")
    run.add_argument("--work", action="store_true", help="run a worker until the run is idle")
    run.add_argument("--inline-worker", action="store_true")
    a = add("approve", cmd_approve, "approve a run's plan")
    a.add_argument("run")
    w = add("worker", cmd_worker, "process queued tasks until idle")
    w.add_argument("--run")
    s = add("status", cmd_status, "show a run and its tasks")
    s.add_argument("run")
    lk = add("lock", cmd_lock, "lock the selection and queue the one-time holdout evaluation")
    lk.add_argument("run")
    lk.add_argument("--trial")
    lk.add_argument("--rationale")
    lk.add_argument("--work", action="store_true")
    lk.add_argument("--inline-worker", action="store_true")
    rp = add("reproduce", cmd_reproduce, "re-run a trial from its manifest and compare")
    rp.add_argument("trial")
    rp.add_argument("--inline-worker", action="store_true")
    rep = add("report", cmd_report, "write the technical run report")
    rep.add_argument("run")
    rep.add_argument("--out")
    add("serve", cmd_serve, "start the API and command center on localhost")
    d = add("demo", cmd_demo, "run the full Phase 0-2 flagship demo")
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--project", default="demo")
    d.add_argument("--report-dir", default="reports")
    d.add_argument("--inline-worker", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        resolve_ids(args)
        args.fn(args)
    except CommandRejected as exc:
        print("rejected:")
        for r in exc.reasons:
            print(f"  {r}")
        return 2
    except IngestionError as exc:
        print(f"ingestion failed ({exc.code}): {exc.message}")
        return 2
    except ValidationError as exc:
        print("rejected:")
        for e in exc.errors():
            print(f"  {'.'.join(str(p) for p in e['loc']) or 'input'}: {e['msg']}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
