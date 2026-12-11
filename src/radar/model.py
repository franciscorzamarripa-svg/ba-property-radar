"""Expected-price model and opportunity signal.

Two independent views of what a listing "should" cost per m²:

1. MODEL: gradient boosting on log(USD/m²) controlling for neighborhood, sub-neighborhood, type, size, rooms,
   bathrooms, parking, age, expenses, amenities and description keywords. Every listing in the training set is
   scored by a model that did not see it (out-of-fold), so its own price does not leak into its discount.
   A ridge regression on the same features is kept as the baseline the GBM must beat.
2. COMPARABLES: median USD/m² of similar listings (same sub-neighborhood or neighborhood and type, ±25% surface,
   ±1 room), excluding the listing itself.

Discounts are measured in "typical deviations for its size" (z), because the USD/m² of a 250 m² apartment
varies much more than that of a 40 m² one. Thresholds (tuned against planted labels, see evaluation.py):
    strong   = model z <= -1.8 AND comparables z <= -1.0 (>= 5 comparables)
    possible = model z <= -1.2 AND (comparables z <= -0.5 or no comparables)
    over     = model z >= +1.5 AND (comparables z >= +0.8 or no comparables)
The original project used OR between the two views; on synthetic ground truth that flagged ~28% of all
listings with 13% precision, so both views now have to agree.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from radar.clean import add_derived
from radar.schema import AMENITIES

CATEGORICAL = ["property_type", "neighborhood", "sub_neighborhood", "orientation"]
NUMERIC = [
    "log_m2", "rooms", "bedrooms", "bathrooms", "parking", "age_years", "log_expenses", "m2_verified",
    "kw_new", "kw_refurbished", "kw_to_refurbish", "kw_credit", "kw_no_credit", "kw_pre_construction",
    "kw_stairs", "kw_ground_floor", "kw_professional", "kw_financing", *[f"has_{a}" for a in AMENITIES],
]
MIN_CATEGORY = 20
MIN_COMPS = 5
COMPS_LOG_RANGE = 0.25
GBM_PARAMS = dict(max_iter=500, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=20, random_state=0)


def _mad(x: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


@dataclass
class PriceModel:
    categories: dict[str, list[str]] = field(default_factory=dict)
    gbm: HistGradientBoostingRegressor | None = None
    size_knots: tuple[list[float], list[float]] | None = None  # (log m2 centers, sigma per size bin)
    sigma_ref: float = 0.15

    # ------------------------------------------------------------------ features
    def features(self, df: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(index=df.index)
        for c in CATEGORICAL:
            vals = df[c].astype("object").where(df[c].isin(self.categories.get(c, [])), "other")
            X[c] = pd.Categorical(vals.fillna("other"), categories=[*self.categories.get(c, []), "other"])
        X["log_m2"] = np.log(df["m2"])
        X["log_expenses"] = np.log1p(pd.to_numeric(df["expenses_ars"], errors="coerce").clip(lower=0))
        for c in NUMERIC:
            if c not in X:
                X[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
        return X[CATEGORICAL + NUMERIC]

    def _learn_categories(self, df: pd.DataFrame) -> None:
        for c in CATEGORICAL:
            vc = df[c].value_counts()
            self.categories[c] = sorted(vc[vc >= MIN_CATEGORY].index.astype(str))

    @staticmethod
    def _new_gbm() -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(categorical_features="from_dtype", **GBM_PARAMS)

    @staticmethod
    def _new_baseline():
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=MIN_CATEGORY), CATEGORICAL),
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ])
        return make_pipeline(pre, Ridge(alpha=1.0))

    # ------------------------------------------------------------------ training
    def fit_oof(self, df: pd.DataFrame, folds: int = 5) -> tuple[pd.Series, dict]:
        """Fit on `df` (already derived and filtered). Returns out-of-fold log predictions and metrics."""
        self._learn_categories(df)
        X, y = self.features(df), np.log(df["price_m2"].to_numpy())
        oof_gbm, oof_lin = np.zeros(len(X)), np.zeros(len(X))
        X_lin = X.copy()
        for c in CATEGORICAL:
            X_lin[c] = X_lin[c].astype(str)
        for tr, te in KFold(folds, shuffle=True, random_state=0).split(X):
            oof_gbm[te] = self._new_gbm().fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
            oof_lin[te] = self._new_baseline().fit(X_lin.iloc[tr], y[tr]).predict(X_lin.iloc[te])
        self.gbm = self._new_gbm().fit(X, y)

        resid = y - oof_gbm
        log_m2 = np.log(df["m2"].to_numpy())
        bins = pd.qcut(log_m2, 10, duplicates="drop")
        g = pd.DataFrame({"r": resid, "lm": log_m2, "b": bins}).groupby("b", observed=True)
        centers, sig = g["lm"].median().to_list(), g["r"].agg(_mad).to_list()
        self.size_knots = (centers, sig)
        self.sigma_ref = float(np.median(sig))
        metrics = {"n_train": int(len(X)), "gbm": _metrics(y, oof_gbm), "baseline_ridge": _metrics(y, oof_lin)}
        return pd.Series(oof_gbm, index=df.index), metrics

    def predict_log_m2(self, df: pd.DataFrame) -> np.ndarray:
        assert self.gbm is not None, "model not fitted"
        return self.gbm.predict(self.features(df))

    def sigma(self, m2: pd.Series) -> np.ndarray:
        assert self.size_knots is not None
        centers, sig = self.size_knots
        return np.interp(np.log(m2.clip(lower=10).fillna(60)), centers, sig)

    def save(self, path: str | Path) -> None:
        Path(path).write_bytes(pickle.dumps(self))

    @staticmethod
    def load(path: str | Path) -> PriceModel:
        return pickle.loads(Path(path).read_bytes())


def _metrics(y_log: np.ndarray, pred_log: np.ndarray) -> dict:
    ape = np.abs(np.exp(pred_log - y_log) - 1)
    ss_res, ss_tot = ((y_log - pred_log) ** 2).sum(), ((y_log - y_log.mean()) ** 2).sum()
    return {
        "r2_log": round(float(1 - ss_res / ss_tot), 3),
        "median_ape": round(float(np.median(ape)), 3),
        "within_10pct": round(float((ape <= 0.10).mean()), 3),
        "within_20pct": round(float((ape <= 0.20).mean()), 3),
    }


# ---------------------------------------------------------------------- comparables
def comparables(df: pd.DataFrame) -> pd.DataFrame:
    """Median USD/m² of similar listings; tries sub-neighborhood first, then neighborhood."""
    out = pd.DataFrame({"comps_n": 0, "comps_median_m2": np.nan}, index=df.index)
    ref = df[~df["suspicious"] & ~df["special_sale"]]
    for level in ["sub_neighborhood", "neighborhood"]:
        pending = out.index[out["comps_n"] < MIN_COMPS]
        if not len(pending):
            break
        for key, g in df.loc[pending].groupby([level, "property_type"], observed=True):
            r = ref[(ref[level] == key[0]) & (ref["property_type"] == key[1])]
            if len(r) < MIN_COMPS:
                continue
            lm_r, rooms_r = np.log(r["m2"].to_numpy()), r["rooms"].astype(float).to_numpy()
            pm_r, ids_r = r["price_m2"].to_numpy(), r.index.to_numpy()
            for idx, lm, rooms in zip(g.index, np.log(g["m2"].to_numpy()), g["rooms"].astype(float), strict=True):
                ok = (np.abs(lm_r - lm) <= COMPS_LOG_RANGE) & (ids_r != idx)
                if not np.isnan(rooms):
                    ok &= np.isnan(rooms_r) | (np.abs(rooms_r - rooms) <= 1)
                n = int(ok.sum())
                if n >= MIN_COMPS:
                    out.at[idx, "comps_n"] = n
                    out.at[idx, "comps_median_m2"] = float(np.median(pm_r[ok]))
    return out


# ---------------------------------------------------------------------- end-to-end scoring
def score(listings: pd.DataFrame, folds: int = 5) -> tuple[pd.DataFrame, PriceModel, dict]:
    """Fit the model on clean listings and score every listing. Returns (scored frame, model, metrics)."""
    df = add_derived(listings)
    model = PriceModel()
    train = ~df["suspicious"] & ~df["special_sale"]
    oof, metrics = model.fit_oof(df[train], folds=folds)

    pred = pd.Series(np.nan, index=df.index)
    pred.loc[oof.index] = oof
    rest = df.index[~train & df["m2"].notna() & (df["m2"] > 0)]
    if len(rest):
        pred.loc[rest] = model.predict_log_m2(df.loc[rest])

    sigma = pd.Series(model.sigma(df["m2"]), index=df.index)
    df["expected_m2"] = np.exp(pred).round(0)
    df["expected_price_usd"] = (df["expected_m2"] * df["m2"]).round(-2)
    df["discount_model"] = (df["price_m2"] / df["expected_m2"] - 1).round(3)
    df["z_model"] = ((np.log(df["price_m2"]) - pred) / sigma).round(2)

    comps = comparables(df)
    df["comps_n"], df["comps_median_m2"] = comps["comps_n"], comps["comps_median_m2"].round(0)
    has_comps = df["comps_n"] >= MIN_COMPS
    df["discount_comps"] = (df["price_m2"] / df["comps_median_m2"] - 1).where(has_comps).round(3)
    df["z_comps"] = (np.log(df["price_m2"] / df["comps_median_m2"]) / sigma).where(has_comps).round(2)

    zm, zc = df["z_model"], df["z_comps"]
    clean = ~df["suspicious"] & ~df["special_sale"]
    strong = clean & (zm <= -1.8) & (zc <= -1.0)
    possible = clean & ~strong & (zm <= -1.2) & (zc.fillna(-9) <= -0.5)
    over = clean & (zm >= 1.5) & (zc.fillna(9) >= 0.8)
    df["signal"] = np.select([strong, possible, over], ["strong", "possible", "overpriced"], default="market")
    df.loc[df["suspicious"], "signal"] = "unreliable"
    df.loc[df["special_sale"] & ~df["suspicious"], "signal"] = "special_sale"

    combined = (0.7 * zm + 0.3 * zc.fillna(zm)).clip(upper=0)
    df["opportunity_score"] = (100 * (-combined / 3).clip(0, 1)).round(0).where(clean, 0).astype(int)
    df["confidence"] = np.select(
        [df["m2_verified"] & (df["comps_n"] >= 10), df["comps_n"] >= MIN_COMPS], ["high", "medium"], default="low"
    )
    metrics["signals"] = df["signal"].value_counts().to_dict()
    metrics["sigma_ref"] = round(model.sigma_ref, 3)
    return df, model, metrics
