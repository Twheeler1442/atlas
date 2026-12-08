"""Synthetic business data. Invented, permission-free, and seeded so every run is reproducible.

Mimics a fiber provider's weekly address-growth process: new addresses arrive
by ZIP, some ZIPs are serviceable, and past mailer campaigns tell us who converted.
"""
from __future__ import annotations

import math
import random
import sqlite3
from datetime import date, timedelta

BUILDING_TYPES = ["SFH", "MDU", "Townhome", "Business"]
SERVICEABLE_ZIPS = [f"809{n:02d}" for n in range(3, 23)]          # 20 ZIPs with fiber
FUTURE_ZIPS = [f"808{n:02d}" for n in range(10, 20)]              # 10 ZIPs not live yet
ALL_ZIPS = SERVICEABLE_ZIPS + FUTURE_ZIPS
STREETS = ["Pikes Peak Ave", "Academy Blvd", "Union Blvd", "Garden of the Gods Rd", "Woodmen Rd", "Platte Ave", "Nevada Ave", "Briargate Pkwy", "Constitution Ave", "Austin Bluffs Pkwy"]


def _features(r: random.Random) -> dict:
    bt = r.choices(BUILDING_TYPES, weights=[60, 22, 13, 5])[0]
    return {
        "building_type": bt,
        "median_income_k": round(max(28, r.gauss(78, 22)), 1),
        "density_per_sqmi": round(max(150, r.lognormvariate(7.6, 0.6)), 0),
        "dist_to_node_ft": round(abs(r.gauss(900, 650)), 0),
        "competitor_fiber": int(r.random() < 0.28),
        "prior_inquiry": int(r.random() < 0.12),
        "housing_age_yrs": round(max(0, r.gauss(28, 16)), 1),
    }


def true_logit(f: dict, month_index: int = 0) -> float:
    """Ground-truth conversion process (unknown to the model)."""
    z = -2.6
    z += 0.018 * (f["median_income_k"] - 75)
    z += 0.25 * math.log(f["density_per_sqmi"] / 2000)
    z -= 0.00045 * f["dist_to_node_ft"]
    z -= 0.85 * f["competitor_fiber"]
    z += 1.35 * f["prior_inquiry"]
    z += {"SFH": 0.0, "MDU": 0.35, "Townhome": 0.15, "Business": -0.4}[f["building_type"]]
    z += 0.012 * min(f["housing_age_yrs"], 40) - 0.006 * max(0, f["housing_age_yrs"] - 40)
    z += 0.35 * f["prior_inquiry"] * (f["median_income_k"] > 90)
    z += 0.02 * month_index  # mild drift: response improves slowly over time
    return z


def campaign_history(n: int = 24000, seed: int = 7) -> list[dict]:
    """Past mailer campaigns, Jan 2025 to Oct 2026, with observed conversions."""
    r = random.Random(seed)
    start = date(2025, 1, 6)
    rows = []
    for i in range(n):
        f = _features(r)
        week = r.randrange(0, 95)
        d = start + timedelta(weeks=week)
        mi = (d.year - 2025) * 12 + d.month - 1
        p = 1 / (1 + math.exp(-true_logit(f, mi)))
        rows.append({**f, "campaign_date": d.isoformat(), "converted": int(r.random() < p)})
    return rows


def seed_business_data(con: sqlite3.Connection, seed: int = 11, per_zip: int = 120) -> None:
    r = random.Random(seed)
    con.execute("DELETE FROM candidate_addresses")
    con.execute("DELETE FROM serviceability_windows")
    for i, z in enumerate(SERVICEABLE_ZIPS):
        con.execute("INSERT INTO serviceability_windows VALUES (?,?)", (z, (date(2026, 3, 1) + timedelta(days=9 * i)).isoformat()))
    for i, z in enumerate(FUTURE_ZIPS):
        con.execute("INSERT INTO serviceability_windows VALUES (?,?)", (z, (date(2027, 2, 1) + timedelta(days=14 * i)).isoformat()))
    rows = []
    k = 0
    for z in ALL_ZIPS:
        for _ in range(per_zip):
            k += 1
            f = _features(r)
            eff = date(2026, 9, 1) + timedelta(days=r.randrange(0, 98))
            rows.append((f"A{k:06d}", f"{r.randrange(100, 9999)} {r.choice(STREETS)}", z, eff.isoformat(),
                         f["building_type"], f["median_income_k"], f["density_per_sqmi"], f["dist_to_node_ft"],
                         f["competitor_fiber"], f["prior_inquiry"], f["housing_age_yrs"], None))
    con.executemany("INSERT INTO candidate_addresses VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
