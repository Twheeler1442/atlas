"""Benchmark fixture: what the planted leaks would have done to the scores.

Runs the same mission twice on the same synthetic data in a throwaway store:
  clean  - findings accepted, leaky columns excluded (the normal path)
  leaky  - leakage findings dismissed on purpose so the leaky columns stay in (designated fixture only)
Both runs stop at the validation comparison; neither touches its holdout. Writes docs/benchmarks/leakage_ablation.json.

    python scripts/leakage_ablation.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from atlas.config import Settings  # noqa: E402
from atlas.contracts import Disposition, FindingStatus  # noqa: E402
from atlas.data_engine.synthetic import SyntheticConfig, generate  # noqa: E402
from atlas.experiment_engine.worker import Worker  # noqa: E402
from atlas.service import Atlas  # noqa: E402

LEAK_CHECKS = {"post_outcome_feature", "target_proxy"}


def run(mode: str, csv: bytes, root: Path) -> dict:
    a = Atlas(
        Settings(
            env="test",
            db_path=root / mode / "atlas.db",
            artifact_root=root / mode / "art",
            data_root=root / mode / "data",
        )
    )
    pid = a.ensure_project(mode)
    dv = a.ingest(pid, "telecom_churn.csv", csv)
    contract = json.loads((ROOT / "config" / "missions" / "telecom_churn_30d.json").read_text())
    contract["dataset_version_id"] = dv["id"]
    mv = a.create_mission_version(pid, contract, created_by="benchmark", reason=f"{mode} fixture")
    for f in a.investigate(mv["id"])["findings"]:
        if f["status"] != FindingStatus.OPEN:
            continue
        if f["check"] in LEAK_CHECKS and mode == "leaky":
            d = Disposition(
                status="dismissed",
                actor="benchmark",
                rationale="designated leakage fixture: keep the leak to measure its effect",
            )
        elif f["check"] in LEAK_CHECKS | {"identifier_as_feature"}:
            d = Disposition(status="accepted", actor="benchmark", rationale="exclude")
        else:
            continue
        a.disposition(f["finding_id"], d)
    mv2 = a.apply_accepted_findings(mv["id"], actor="benchmark") or mv
    if mv2["id"] != mv["id"]:
        a.investigate(mv2["id"])
        for f in a.findings(mv2["id"]):
            if f["status"] == FindingStatus.OPEN and f["check"] in LEAK_CHECKS:
                a.disposition(
                    f["finding_id"],
                    Disposition(
                        status="dismissed", actor="benchmark", rationale="designated leakage fixture"
                    ),
                )
    snap = a.start_run(mv2["id"], actor="benchmark", approve_plan=True)
    Worker(a, f"w-{mode}").run_until_idle(snap["run"]["id"])
    ev = a.evaluation(snap["run"]["id"])
    best = ev["leaderboard"][0]
    return {
        "mode": mode,
        "excluded_features": mv2["contract"]["excluded_features"],
        "best_trial": {"adapter": best["adapter"], "params": best["params"]},
        "validation_average_precision": best["validation"]["average_precision"],
        "validation_roc_auc": best["validation"]["roc_auc"]["value"],
        "baseline_average_precision": next(
            r for r in ev["leaderboard"] if r["trial_id"] == ev["baseline_trial_id"]
        )["validation"]["average_precision"]["value"],
    }


def main() -> None:
    df, manifest = generate(SyntheticConfig(seed=7))
    csv = df.to_csv(index=False, lineterminator="\n").encode()
    with tempfile.TemporaryDirectory() as tmp:
        results = [run(m, csv, Path(tmp)) for m in ("clean", "leaky")]
    out = {
        "dataset": {"generator": manifest["generator_version"], "seed": 7, "rows": manifest["rows"]},
        "scope": "validation window only; holdouts untouched",
        "results": results,
    }
    dest = ROOT / "docs" / "benchmarks" / "leakage_ablation.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    for r in results:
        ap = r["validation_average_precision"]
        print(
            f"{r['mode']:<6} AP {ap['value']:.4f} ({ap['ci_low']:.4f} to {ap['ci_high']:.4f})  ROC AUC {r['validation_roc_auc']:.4f}  excluded={r['excluded_features']}"
        )
    print(f"-> {dest}")


if __name__ == "__main__":
    main()
