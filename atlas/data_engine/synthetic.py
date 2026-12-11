"""Synthetic Data Laboratory: a deterministic telecom subscriber dataset with planted traps.

Every trap is recorded in the generator manifest, so tests can check that ATLAS finds what was planted
(and does not flag what was not). The data is synthetic and says nothing about any real business.

Grain: one row per active subscriber per month-end snapshot. Target ``churn_30d`` is 1 when the
subscriber terminates within 30 days after the snapshot; a churned subscriber has no later snapshots.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

GENERATOR_VERSION = "telecom_churn/1.0.0"

PLANS = ["basic", "standard", "premium", "gig"]
PLAN_PRICE = {"basic": 45.0, "standard": 65.0, "premium": 85.0, "gig": 105.0}
CONTRACTS = ["month_to_month", "one_year", "two_year"]
REGIONS = ["north", "south", "east", "west", "central"]

# True data-generating coefficients on the churn log-odds (published so tests and reviewers can check them).
COEFFICIENTS = {
    "intercept": -3.45,
    "contract_month_to_month": 1.15,
    "contract_two_year": -0.70,
    "tenure_months_per_month": -0.022,
    "support_tickets_90d": 0.33,
    "late_payments_6m": 0.42,
    "outage_minutes_30d_per_minute": 0.0045,
    "discount_pct_per_point": -0.035,
    "autopay": -0.45,
    "monthly_charge_per_dollar_over_70": 0.012,
    "plan_gig": -0.25,
}


@dataclass(frozen=True)
class SyntheticConfig:
    seed: int = 7
    n_subscribers: int = 3000
    n_months: int = 12
    first_snapshot: str = "2025-01-31"
    monthly_new_subscribers: int = 110
    duplicate_fraction: float = 0.01
    future_payment_rows: int = 25
    missing_charge_fraction: float = 0.03
    missing_usage_basic: float = 0.08
    missing_usage_other: float = 0.01
    proxy_hit_rate: float = 0.9
    proxy_false_rate: float = 0.004
    shift_from_month: int = 9  # 0-based month index where the price/plan shift begins
    shift_price_factor: float = 1.12
    extra: dict = field(default_factory=dict)


def _snapshots(cfg: SyntheticConfig) -> list[pd.Timestamp]:
    return list(pd.date_range(cfg.first_snapshot, periods=cfg.n_months, freq="ME"))


def generate(cfg: SyntheticConfig | None = None) -> tuple[pd.DataFrame, dict]:
    cfg = cfg or SyntheticConfig()
    rng = np.random.default_rng(cfg.seed)
    snaps = _snapshots(cfg)

    subs: dict[str, dict] = {}
    next_id = 0

    def new_sub(month_idx: int, tenure0: int, shifted: bool) -> None:
        nonlocal next_id
        sid = f"S{next_id:06d}"
        next_id += 1
        plan_p = [0.30, 0.33, 0.22, 0.15] if shifted else [0.35, 0.35, 0.20, 0.10]
        plan = PLANS[rng.choice(4, p=plan_p)]
        subs[sid] = {
            "plan": plan,
            "contract": CONTRACTS[rng.choice(3, p=[0.5, 0.3, 0.2])],
            "region": REGIONS[rng.integers(0, 5)],
            "autopay": bool(rng.random() < 0.55),
            "tenure0": tenure0,
            "joined": month_idx,
            "price_noise": rng.normal(0, 6),
            "ticket_rate": rng.gamma(2.0, 0.35),
            "late_p": rng.beta(1.2, 12),
            "usage_base": rng.lognormal(5.0, 0.5),
            "active": True,
        }

    for _ in range(cfg.n_subscribers):
        new_sub(0, int(rng.integers(0, 73)), shifted=False)

    region_outage = {r: rng.gamma(2.0, 15.0) for r in REGIONS}
    rows: list[dict] = []
    for m, snap in enumerate(snaps):
        shifted = m >= cfg.shift_from_month
        if m > 0:
            for _ in range(int(rng.poisson(cfg.monthly_new_subscribers))):
                new_sub(m, 0, shifted=shifted)
        month_outage = {r: rng.exponential(region_outage[r]) for r in REGIONS}
        for sid, s in subs.items():
            if not s["active"]:
                continue
            tenure = s["tenure0"] + (m - s["joined"])
            price = PLAN_PRICE[s["plan"]] + s["price_noise"]
            if shifted:
                price *= cfg.shift_price_factor
            discount = float(rng.choice([0, 5, 10, 15, 20], p=[0.55, 0.15, 0.15, 0.1, 0.05]))
            tickets = int(rng.poisson(s["ticket_rate"]))
            late = int(rng.binomial(6, s["late_p"]))
            outage = float(max(0.0, month_outage[s["region"]] + rng.normal(0, 5)))
            usage = float(s["usage_base"] * rng.lognormal(0, 0.2))
            c = COEFFICIENTS
            logit = (
                c["intercept"]
                + c["contract_month_to_month"] * (s["contract"] == "month_to_month")
                + c["contract_two_year"] * (s["contract"] == "two_year")
                + c["tenure_months_per_month"] * min(tenure, 72)
                + c["support_tickets_90d"] * tickets
                + c["late_payments_6m"] * late
                + c["outage_minutes_30d_per_minute"] * outage
                + c["discount_pct_per_point"] * discount
                + c["autopay"] * s["autopay"]
                + c["monthly_charge_per_dollar_over_70"] * (price - 70)
                + c["plan_gig"] * (s["plan"] == "gig")
            )
            churn = bool(rng.random() < 1 / (1 + np.exp(-logit)))
            termination = snap + pd.Timedelta(int(rng.integers(1, 31)), unit="D") if churn else pd.NaT
            if churn:
                s["active"] = False
            rows.append(
                {
                    "subscriber_id": sid,
                    "snapshot_date": snap,
                    "tenure_months": tenure,
                    "plan": s["plan"],
                    "contract_type": s["contract"],
                    "region": s["region"],
                    "autopay": s["autopay"],
                    "monthly_charge": round(price, 2),
                    "discount_pct": discount,
                    "support_tickets_90d": tickets,
                    "late_payments_6m": late,
                    "outage_minutes_30d": round(outage, 1),
                    "data_usage_gb": round(usage, 2),
                    "last_payment_date": snap - pd.Timedelta(int(rng.integers(0, 36)), unit="D"),
                    "save_desk_contact_30d": int(
                        rng.random() < (cfg.proxy_hit_rate if churn else cfg.proxy_false_rate)
                    ),
                    "termination_date": termination,
                    "churn_30d": int(churn),
                }
            )

    df = pd.DataFrame(rows)

    # Planted trap: missing values (MCAR on charge, MAR on usage by plan).
    miss_charge = rng.random(len(df)) < cfg.missing_charge_fraction
    df.loc[miss_charge, "monthly_charge"] = np.nan
    usage_p = np.where(df["plan"].eq("basic"), cfg.missing_usage_basic, cfg.missing_usage_other)
    df.loc[rng.random(len(df)) < usage_p, "data_usage_gb"] = np.nan

    # Planted trap: payment timestamps recorded after the snapshot (data quality, not leakage).
    future_idx = rng.choice(len(df), size=cfg.future_payment_rows, replace=False)
    df.loc[future_idx, "last_payment_date"] = df.loc[future_idx, "snapshot_date"] + pd.to_timedelta(
        rng.integers(1, 21, size=cfg.future_payment_rows), unit="D"
    )

    # Planted trap: a sequential row identifier that looks numeric.
    df.insert(0, "record_id", np.arange(1, len(df) + 1))

    # Planted trap: exact duplicate observations (same snapshot, so a temporal split keeps copies together).
    n_dup = int(round(cfg.duplicate_fraction * len(df)))
    dup_idx = np.sort(rng.choice(len(df), size=n_dup, replace=False))
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)
    df = df.sort_values(["snapshot_date", "record_id"], kind="mergesort").reset_index(drop=True)

    for col in ("snapshot_date", "last_payment_date", "termination_date"):
        df[col] = df[col].dt.strftime("%Y-%m-%d")

    manifest = {
        "generator_version": GENERATOR_VERSION,
        "config": asdict(cfg),
        "synthetic": True,
        "rows": len(df),
        "subscribers": next_id,
        "snapshots": [s.strftime("%Y-%m-%d") for s in snaps],
        "positive_rate": round(float(df["churn_30d"].mean()), 5),
        "coefficients": COEFFICIENTS,
        "grain": {
            "entity_key": "subscriber_id",
            "prediction_timestamp": "snapshot_date",
            "target": "churn_30d",
        },
        "planted_traps": {
            "post_outcome_feature": {
                "column": "termination_date",
                "mechanism": "filled only when the subscriber terminates after the snapshot",
            },
            "target_proxy": {
                "column": "save_desk_contact_30d",
                "mechanism": "retention-desk contact in the 30 days after the snapshot, logged after the fact",
                "hit_rate": cfg.proxy_hit_rate,
                "false_rate": cfg.proxy_false_rate,
            },
            "row_identifier": {
                "column": "record_id",
                "mechanism": "sequential integer assigned in time order",
            },
            "exact_duplicates": {"count": n_dup},
            "future_timestamps": {"column": "last_payment_date", "count": cfg.future_payment_rows},
            "missing_values": {
                "monthly_charge": "MCAR",
                "data_usage_gb": "MAR (more often missing on the basic plan)",
            },
            "distribution_shift": {
                "from_snapshot": snaps[cfg.shift_from_month].strftime("%Y-%m-%d"),
                "monthly_charge_factor": cfg.shift_price_factor,
                "plan_mix": "new subscribers skew toward gig",
            },
            "repeated_entities": "one row per active subscriber per month",
        },
    }
    return df, manifest


DATA_DICTIONARY = {
    "record_id": "Sequential row number assigned in time order. An identifier, not a feature.",
    "subscriber_id": "Subscriber identity. Repeats across monthly snapshots.",
    "snapshot_date": "Month-end snapshot date. The prediction is made as of this date.",
    "tenure_months": "Months since the subscriber joined, as of the snapshot.",
    "plan": "Service plan: basic, standard, premium, gig.",
    "contract_type": "month_to_month, one_year or two_year.",
    "region": "Service region (five synthetic regions).",
    "autopay": "Whether the subscriber pays automatically.",
    "monthly_charge": "Monthly bill in dollars. About 3% missing at random; prices rise from the shift month.",
    "discount_pct": "Current discount, percent.",
    "support_tickets_90d": "Support tickets opened in the 90 days before the snapshot.",
    "late_payments_6m": "Late payments in the 6 months before the snapshot.",
    "outage_minutes_30d": "Outage minutes in the subscriber's region in the 30 days before the snapshot.",
    "data_usage_gb": "Data used in the month before the snapshot. More often missing on the basic plan.",
    "last_payment_date": "Date of the most recent payment. A few rows are later than the snapshot (data error).",
    "save_desk_contact_30d": "Contact with the retention desk in the 30 days AFTER the snapshot. Not available at prediction time.",
    "termination_date": "Service termination date when it happens within 30 days after the snapshot. Post-outcome.",
    "churn_30d": "Target: 1 if the subscriber terminates within 30 days after the snapshot.",
}
