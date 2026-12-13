"""Environment fingerprint and reproduction comparison."""

from __future__ import annotations

import importlib.metadata as md
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import atlas

PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "joblib", "pyarrow", "pydantic")
METRIC_TOLERANCE = (
    1e-9  # absolute; CPU float math with fixed seeds is expected to match exactly on one machine
)


def git_commit() -> str | None:
    root = Path(atlas.__file__).resolve().parent.parent
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return out.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return None


def environment_fingerprint() -> dict[str, Any]:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = md.version(p)
        except md.PackageNotFoundError:
            versions[p] = None
    return {
        "atlas_version": atlas.__version__,
        "code_commit": git_commit(),
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "packages": versions,
    }


def environment_differences(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    diffs = []
    for key in ("python", "platform", "machine", "atlas_version", "code_commit"):
        if a.get(key) != b.get(key):
            diffs.append(f"{key}: {a.get(key)} -> {b.get(key)}")
    for pkg in PACKAGES:
        if a.get("packages", {}).get(pkg) != b.get("packages", {}).get(pkg):
            diffs.append(f"{pkg}: {a['packages'].get(pkg)} -> {b['packages'].get(pkg)}")
    return diffs


def compare_manifests(
    original: dict[str, Any], rerun: dict[str, Any], tolerance: float = METRIC_TOLERANCE
) -> dict[str, Any]:
    checks = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    check(
        "dataset_hash",
        original["dataset"]["content_hash"] == rerun["dataset"]["content_hash"],
        original["dataset"]["content_hash"],
    )
    check(
        "split_scope_hash",
        original["split"]["scope_hash"] == rerun["split"]["scope_hash"],
        original["split"]["scope_hash"],
    )
    check(
        "feature_plan_hash",
        original["feature_plan_hash"] == rerun["feature_plan_hash"],
        original["feature_plan_hash"],
    )
    check(
        "adapter_and_params",
        (original["adapter"], original["params"]) == (rerun["adapter"], rerun["params"]),
        str(original["params"]),
    )
    check("seed", original["seed"] == rerun["seed"], str(original["seed"]))
    metric_diffs = []
    for key, v in original["metrics"].items():
        w = rerun["metrics"].get(key)
        if v is None or w is None:
            ok = v is None and w is None
            diff = None
        else:
            diff = abs(v - w)
            ok = diff <= tolerance
        metric_diffs.append(
            {"metric": key, "original": v, "rerun": w, "abs_diff": diff, "within_tolerance": ok}
        )
    check(
        "metrics_within_tolerance",
        all(m["within_tolerance"] for m in metric_diffs),
        f"{sum(m['within_tolerance'] for m in metric_diffs)}/{len(metric_diffs)} metrics within {tolerance}",
    )
    check(
        "validation_predictions_identical",
        original["predictions_hash"] == rerun["predictions_hash"],
        "hash of (row, label, probability) for every validation row",
    )
    env_diffs = environment_differences(original["environment"], rerun["environment"])
    return {
        "matched": all(c["passed"] for c in checks),
        "tolerance": tolerance,
        "checks": checks,
        "metric_differences": metric_diffs,
        "environment_differences": env_diffs,
        "note": "environment differences are listed because they can legitimately change floating-point results",
    }
