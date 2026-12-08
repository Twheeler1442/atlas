"""Propensity model: LightGBM on past campaigns, temporal split, isotonic calibration.

Trained once, saved as a versioned artifact. The workflow only ever scores with
a pinned version, and every score row records which version produced it.
"""
from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .data import BUILDING_TYPES, campaign_history

NUMERIC = ["median_income_k", "density_per_sqmi", "dist_to_node_ft", "competitor_fiber", "prior_inquiry", "housing_age_yrs"]
FEATURES = NUMERIC + [f"bt_{b}" for b in BUILDING_TYPES[1:]]
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
TRAIN_END, CALIB_END = "2026-04-01", "2026-07-01"


def featurize(rows: list[dict]) -> np.ndarray:
    return np.array([[float(r[c]) for c in NUMERIC] + [1.0 if r["building_type"] == b else 0.0 for b in BUILDING_TYPES[1:]] for r in rows])


@dataclass
class Propensity:
    booster: object
    iso: IsotonicRegression
    version: str
    metrics: dict

    def predict(self, rows: list[dict]) -> np.ndarray:
        if not rows:
            return np.array([])
        raw = self.booster.predict(featurize(rows))
        return np.clip(self.iso.predict(raw), 0.0, 1.0)


def _ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def _prec_at(y: np.ndarray, s: np.ndarray, frac: float) -> float:
    k = max(1, int(len(s) * frac))
    return float(y[np.argsort(-s)[:k]].mean())


def train(seed: int = 7) -> Propensity:
    import lightgbm as lgb

    hist = campaign_history(seed=seed)
    tr = [r for r in hist if r["campaign_date"] < TRAIN_END]
    ca = [r for r in hist if TRAIN_END <= r["campaign_date"] < CALIB_END]
    te = [r for r in hist if r["campaign_date"] >= CALIB_END]
    ytr, yca, yte = (np.array([r["converted"] for r in s]) for s in (tr, ca, te))
    params = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_child_samples=60,
                  feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=seed)
    dtr = lgb.Dataset(featurize(tr), ytr, feature_name=FEATURES)
    dca = lgb.Dataset(featurize(ca), yca, reference=dtr)
    booster = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dca],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
    iso = IsotonicRegression(out_of_bounds="clip").fit(booster.predict(featurize(ca)), yca)
    p = np.clip(iso.predict(booster.predict(featurize(te))), 0, 1)
    # Baseline: what a marketer would do without a model (prior inquiry first, then income).
    base = np.array([r["prior_inquiry"] * 1000 + r["median_income_k"] for r in te])
    metrics = {
        "split": {"train": len(tr), "calibration": len(ca), "test": len(te), "train_end": TRAIN_END, "calib_end": CALIB_END},
        "base_rate_test": round(float(yte.mean()), 4),
        "roc_auc": round(float(roc_auc_score(yte, p)), 4),
        "pr_auc": round(float(average_precision_score(yte, p)), 4),
        "brier": round(float(brier_score_loss(yte, p)), 4),
        "ece": round(_ece(yte, p), 4),
        "precision_top10": round(_prec_at(yte, p, 0.10), 4),
        "baseline_precision_top10": round(_prec_at(yte, base, 0.10), 4),
        "baseline_roc_auc": round(float(roc_auc_score(yte, base)), 4),
        "best_iteration": int(booster.best_iteration),
    }
    metrics["lift_top10_vs_baseline"] = round(metrics["precision_top10"] / metrics["baseline_precision_top10"], 2)
    blob = booster.model_to_string() + json.dumps(params, sort_keys=True)
    version = "prop-" + hashlib.sha256(blob.encode()).hexdigest()[:10]
    return Propensity(booster, iso, version, metrics)


def save(m: Propensity) -> Path:
    MODEL_DIR.mkdir(exist_ok=True)
    path = MODEL_DIR / f"{m.version}.pkl"
    with open(path, "wb") as f:
        pickle.dump(m, f)
    (MODEL_DIR / "current.json").write_text(json.dumps({"version": m.version, "metrics": m.metrics}, indent=2))
    return path


_cache: dict[str, Propensity] = {}


def load(version: str | None = None) -> Propensity:
    if version is None:
        cur = MODEL_DIR / "current.json"
        if not cur.exists():
            save(train())
        version = json.loads(cur.read_text())["version"]
    if version not in _cache:
        with open(MODEL_DIR / f"{version}.pkl", "rb") as f:
            _cache[version] = pickle.load(f)
    return _cache[version]
