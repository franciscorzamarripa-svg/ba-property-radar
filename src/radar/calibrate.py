"""Learn the parameters of the synthetic generator from real listings.

Only aggregates leave the private data: shares, medians, spreads and the coefficients of a simple log-linear
price model. Every group must have at least MIN_GROUP listings, so no individual listing can be recovered.
The output is data/calibration/calibration.json, which is the only artifact derived from real data that is
committed to the repository."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from radar.clean import add_derived
from radar.schema import AMENITIES, ORIENTATIONS

MIN_GROUP = 30
AGE_BUCKETS = [(-1, 0, "new"), (0, 15, "1-15"), (15, 40, "16-40"), (40, 200, "40+")]
KEYWORDS = ["kw_to_refurbish", "kw_refurbished", "kw_credit", "kw_no_credit", "kw_pre_construction",
            "kw_stairs", "kw_ground_floor", "kw_financing"]


def _age_bucket(age: pd.Series) -> pd.Series:
    out = pd.Series("unknown", index=age.index)
    for lo, hi, name in AGE_BUCKETS:
        out[(age > lo) & (age <= hi)] = name
    return out


def _shares(s: pd.Series) -> dict[str, float]:
    vc = s.value_counts()
    vc = vc[vc >= MIN_GROUP]
    return {str(k): round(float(v / vc.sum()), 4) for k, v in vc.items()}


def calibrate(listings: pd.DataFrame) -> dict:
    df = add_derived(listings)
    df = df[~df["suspicious"] & ~df["special_sale"] & df["m2_verified"]].copy()
    df["area"] = df["sub_neighborhood"].fillna(df["neighborhood"])
    area_counts = df["area"].value_counts()
    df = df[df["area"].isin(area_counts[area_counts >= MIN_GROUP].index)]
    df["age_bucket"] = _age_bucket(df["age_years"].astype(float))
    df["log_m2"] = np.log(df["m2"])

    areas = {}
    for area, g in df.groupby("area"):
        areas[area] = {
            "neighborhood": g["neighborhood"].mode().iat[0],
            "share": round(len(g) / len(df), 4),
            "lat": [round(float(g["lat"].median()), 4), round(float(g["lat"].std()), 4)],
            "lng": [round(float(g["lng"].median()), 4), round(float(g["lng"].std()), 4)],
            "parking_rate": round(float((g["parking"] > 0).mean()), 3),
        }

    types = {}
    for t, g in df.groupby("property_type"):
        if len(g) < MIN_GROUP:
            continue
        rooms = g["rooms"].dropna().astype(int).clip(1, 6)
        size = {}
        for r, gr in g.groupby(g["rooms"].fillna(2).astype(int).clip(1, 6)):
            if len(gr) >= MIN_GROUP:
                size[str(r)] = [round(float(gr["log_m2"].mean()), 3), round(float(gr["log_m2"].std()), 3)]
        uncovered = g["total_m2"] / g["covered_m2"] - 1
        types[t] = {
            "share": round(len(g) / len(df), 4),
            "rooms": _shares(rooms),
            "log_m2_by_rooms": size,
            "uncovered_rate": round(float((uncovered > 0.05).mean()), 3),
            "uncovered_ratio_median": round(float(uncovered[uncovered > 0.05].median()), 3),
        }

    ages = df.loc[df["age_years"].notna(), "age_years"].astype(int)
    age_hist = {str(k): v for k, v in _shares((ages // 5 * 5).clip(upper=80)).items()}
    amen = {}
    for bucket, g in df.groupby("age_bucket"):
        if len(g) >= MIN_GROUP:
            amen[bucket] = {a: round(float(g[f"has_{a}"].mean()), 3) for a in AMENITIES}

    # Log-linear price model with interpretable effects (used to generate prices, not to score listings).
    X = pd.get_dummies(df[["area", "property_type", "age_bucket", "orientation"]].fillna("none"), dtype=float)
    X["log_m2"] = df["log_m2"] - df["log_m2"].mean()
    X["parking"] = (df["parking"] > 0).astype(float)
    for a in AMENITIES:
        X[f"has_{a}"] = df[f"has_{a}"].astype(float)
    for k in KEYWORDS:
        X[k] = df[k].astype(float)
    y = np.log(df["price_m2"])
    ridge = Ridge(alpha=1.0).fit(X, y)
    resid = y - ridge.predict(X)
    coefs = {c: round(float(v), 4) for c, v in zip(X.columns, ridge.coef_, strict=True)}

    exp_mask = df["expenses_ars"].fillna(0) > 1000
    ge = df[exp_mask]
    a_count = ge[[f"has_{a}" for a in AMENITIES]].sum(axis=1)
    Xe = np.column_stack([np.ones(len(ge)), ge["log_m2"], a_count])
    beta, *_ = np.linalg.lstsq(Xe, np.log(ge["expenses_ars"]), rcond=None)
    exp_resid = np.log(ge["expenses_ars"]) - Xe @ beta

    return {
        "n_listings": int(len(df)),
        "min_group": MIN_GROUP,
        "areas": areas,
        "types": types,
        "age_hist_5y": age_hist,
        "age_unknown_rate": round(float(df["age_years"].isna().mean()), 3),
        "orientation": {k: v for k, v in _shares(df["orientation"].dropna()).items() if k in ORIENTATIONS},
        "amenities_by_age": amen,
        "keyword_rates": {k: round(float(df[k].mean()), 4) for k in KEYWORDS},
        "price_model": {
            "intercept": round(float(ridge.intercept_), 4),
            "log_m2_mean": round(float(df["log_m2"].mean()), 4),
            "coefs": coefs,
            "resid_sigma": round(float(1.4826 * np.median(np.abs(resid - np.median(resid)))), 4),
        },
        "expenses_model": {
            "beta": [round(float(b), 4) for b in beta],
            "sigma": round(float(exp_resid.std()), 4),
            "missing_rate": round(float(1 - exp_mask.mean()), 3),
        },
    }


def save(cal: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(cal, ensure_ascii=False, indent=1), encoding="utf-8")
