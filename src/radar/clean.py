"""Cleaning shared by all sources: derived columns, quality flags and validation against the data contract."""

from __future__ import annotations

import numpy as np
import pandas as pd

from radar.schema import AMENITIES, LISTING_COLUMNS, Listing

PRICE_M2_RANGE = (500.0, 15_000.0)  # USD/m² outside this range is almost always a typo or a non-residential listing
M2_RANGE = (15.0, 1_500.0)
MAX_PRICE_USD = 1_500_000

_NEW_RE = r"a estrenar|en pozo|\bpozo\b|obra nueva"
_REFURB_RE = r"recicl|refaccion"
_TO_REFURB_RE = r"a reciclar|para reciclar|a refaccionar|para refaccionar"
_CREDIT_RE = r"(?<!no )apto cr[eé]dito"
_NO_CREDIT_RE = r"no apto cr[eé]dito"
_PRE_CONSTRUCTION_RE = r"en pozo|\bpozo\b|en construcci[oó]n|en desarrollo|entrega (?:prevista |estimada )?(?:en |para )?(?:\w+ (?:de |del )?)?20[2-3]\d"
_STAIRS_RE = r"por escalera|sin ascensor"
_GROUND_FLOOR_RE = r"planta baja|\bpb\b"
_PROFESSIONAL_RE = r"apto profesional|consultorio"
_FINANCING_RE = r"forma de pago|anticipo|en cuotas|financiaci[oó]n|financiado"
# Sales whose price is not comparable with a regular sale: they are flagged and never reported as opportunities.
_SPECIAL_SALE_RE = r"nuda propiedad|usufructo|subasta|remate|ocupad[oa] por inquilin|con inquilino|venta de derechos|fideicomiso"


# Facts that explain a lower price; the agent shows them next to any "opportunity".
_CAVEAT_NAMES = (
    "pre_construction", "financing", "no_credit", "stairs", "ground_floor", "professional", "to_refurbish",
)


def effective_m2(covered: pd.Series, total: pd.Series) -> pd.Series:
    both = covered.notna() & total.notna()
    homog = covered + 0.3 * (total - covered).clip(lower=0)
    return homog.where(both, covered.fillna(total))


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Columns the model and the search layer need; works on any frame that follows the data contract."""
    df = df.copy()
    df["m2"] = effective_m2(df["covered_m2"], df["total_m2"])
    df["m2_verified"] = df["covered_m2"].notna()
    df["price_m2"] = df["price_usd"] / df["m2"]
    desc = df["description"].fillna("").str.lower()
    df["kw_new"] = desc.str.contains(_NEW_RE) | df["age_years"].eq(0)
    df["kw_refurbished"] = desc.str.contains(_REFURB_RE) & ~desc.str.contains(_TO_REFURB_RE)
    df["kw_to_refurbish"] = desc.str.contains(_TO_REFURB_RE)
    df["kw_credit"] = desc.str.contains(_CREDIT_RE)
    df["kw_no_credit"] = desc.str.contains(_NO_CREDIT_RE)
    df["kw_pre_construction"] = desc.str.contains(_PRE_CONSTRUCTION_RE)
    df["kw_stairs"] = desc.str.contains(_STAIRS_RE)
    df["kw_ground_floor"] = desc.str.contains(_GROUND_FLOOR_RE)
    df["kw_professional"] = desc.str.contains(_PROFESSIONAL_RE)
    df["kw_financing"] = desc.str.contains(_FINANCING_RE)
    df["special_sale"] = desc.str.contains(_SPECIAL_SALE_RE)
    df["caveats"] = [
        [name for name, flag in zip(_CAVEAT_NAMES, row, strict=True) if flag]
        for row in df[[f"kw_{n}" for n in _CAVEAT_NAMES]].itertuples(index=False)
    ]
    for a in AMENITIES:
        df[f"has_{a}"] = df["amenities"].map(lambda xs, a=a: a in xs if isinstance(xs, list | np.ndarray) else False)
    lo, hi = PRICE_M2_RANGE
    df["suspicious"] = (
        ~df["price_m2"].between(lo, hi)
        | ~df["m2"].between(*M2_RANGE)
        | (df["price_usd"] > MAX_PRICE_USD)
    )
    return df


def validate(df: pd.DataFrame, sample: int | None = 500) -> list[str]:
    """Validate rows against the pydantic contract. Returns error messages (empty list = OK)."""
    rows = df[LISTING_COLUMNS]
    if sample and len(rows) > sample:
        rows = rows.sample(sample, random_state=0)
    errors = []
    for rec in rows.to_dict("records"):
        clean = {k: (None if _isna(v) else v) for k, v in rec.items()}
        clean["amenities"] = list(clean["amenities"]) if clean["amenities"] is not None else []
        try:
            Listing(**clean)
        except Exception as e:  # noqa: BLE001 - we collect every validation error
            errors.append(f"{rec.get('id')}: {e}")
    return errors


def _isna(v) -> bool:
    if isinstance(v, list | np.ndarray):
        return False
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False
