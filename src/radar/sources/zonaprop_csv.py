"""Private adapter: turns the CSVs produced by the author's own scraper into the shared data contract.

The scraper itself and its raw data are NOT part of this repository. Point this adapter at a local folder
(e.g. RADAR_PRIVATE_DIR=~/scraper/data/raw/segmentado) to train and validate on real listings; everything
published (demo, README numbers, calibration file) is either synthetic or aggregated."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from radar.schema import AMENITIES

SOURCE = "zonaprop"
# Listing URLs carry a code whose last 5 letters give the real property type (the 'tipo' column says "Otro" a lot).
_TYPE_BY_CODE = {"lapin": "Departamento", "lappa": "Departamento", "lphin": "PH", "lcain": "Casa"}
_FILE_RE = re.compile(r"^zonaprop_[a-z0-9\-]+_\d{4}-\d{2}-\d{2}\.csv$")
_AMENITY_PATTERNS = {
    "balcon": r"balc[oó]n", "terraza": r"terraza", "jardin": r"jard[ií]n", "pileta": r"pileta|piscina",
    "parrilla": r"parrilla", "gimnasio": r"gimnasio|\bgym\b", "sum": r"\bs\.?u\.?m\b|sal[oó]n de usos",
    "baulera": r"baulera", "seguridad": r"seguridad|vigilancia", "amoblado": r"amoblado|amueblado",
}
assert set(_AMENITY_PATTERNS) == set(AMENITIES)


def read_raw(folder: str | Path) -> pd.DataFrame:
    """Read every daily CSV in a folder (scraper output: ';' separated, utf-8-sig)."""
    files = sorted(p for p in Path(folder).expanduser().glob("zonaprop_*.csv") if _FILE_RE.match(p.name))
    if not files:
        raise FileNotFoundError(f"no zonaprop_<zona>_<date>.csv files in {folder}")
    frames = [pd.read_csv(f, sep=";", encoding="utf-8-sig", low_memory=False) for f in files]
    return pd.concat(frames, ignore_index=True)


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _int_or_none(s: pd.Series) -> pd.Series:
    return _num(s).round().astype("Int64")


def normalize(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw scraper rows -> contract rows (residential, for sale, USD, latest snapshot per listing)."""
    df = raw.copy()
    df["id"] = df["id"].astype(str).str.replace(r"\.0$", "", regex=True)
    df = df.sort_values("fecha_scraping").drop_duplicates("id", keep="last")

    link = df["link"].astype(str)
    code = link.str.extract(r"/(?:clasificado|propiedades)/([a-z]{8})-")[0]
    df["property_type"] = code.str[3:].map(_TYPE_BY_CODE)
    keep = (
        df["property_type"].notna()
        & code.str.startswith("ve")  # 'vec...' = venta
        & ~link.str.contains("/emprendimiento/")
        & df["precio_moneda"].eq("USD")
        & _num(df["precio_valor"]).gt(0)
    )
    df = df[keep]
    link = df["link"].astype(str)

    barrio_text = df["barrio"].astype(str)
    neighborhood = df["lis_barrio"].fillna(
        barrio_text.str.split(",").str[-1].str.strip().where(lambda s: s != "Capital Federal",
                                                             barrio_text.str.split(",").str[0].str.strip())
    )
    desc = df["lis_desc"].fillna(df["descripcion_larga"]).fillna(df["descripcion"]).fillna("").astype(str)
    text_for_amenities = (df["amenities"].fillna("") + " " + desc).str.lower()

    age = _num(df["lis_antig"])
    age = age.where(~desc.str.lower().str.contains(r"a estrenar"), 0)
    covered = _num(df["lis_m2_cub"]).fillna(_num(df["m2_cubiertos"]))
    total = _num(df["lis_m2_tot"]).fillna(_num(df["m2_totales"]))
    covered = covered.where(covered > 0)
    total = total.where(total > 0)
    covered = covered.where(~(covered > total * 1.05))  # inconsistent pairs: trust total only

    out = pd.DataFrame({
        "id": "zp-" + df["id"],
        "source": SOURCE,
        "url": link.str.split("?").str[0],
        "property_type": df["property_type"],
        "neighborhood": neighborhood,
        "sub_neighborhood": df["lis_sub"],
        "address": df["lis_dir"].fillna(df["direccion"]),
        "lat": _num(df["lis_lat"]).where(lambda s: s.between(-35, -34)),
        "lng": _num(df["lis_lng"]).where(lambda s: s.between(-59, -58)),
        "price_usd": _num(df["precio_valor"]),
        "expenses_ars": _num(df["expensas"]).where(lambda s: s.between(0, 50_000_000)),
        "covered_m2": covered,
        "total_m2": total,
        "rooms": _int_or_none(df["ambientes"]).where(lambda s: s.between(1, 20)),
        "bedrooms": _int_or_none(df["dormitorios"]).where(lambda s: s.between(0, 15)),
        "bathrooms": _int_or_none(df["banios"]).where(lambda s: s.between(0, 10)),
        "parking": _int_or_none(df["cochera"]).fillna(0).clip(0, 10).astype(int),
        "age_years": age.round().astype("Int64").where(lambda s: s.between(0, 150)),
        "orientation": df["lis_disp"],
        "amenities": [
            [a for a, pat in _AMENITY_PATTERNS.items() if re.search(pat, t)] for t in text_for_amenities
        ],
        "description": desc.str.slice(0, 1500),
        "published_on": pd.to_datetime(df["lis_modificado"].astype(str).str[:10], errors="coerce").dt.date,
        "price_drop_pct": _num(df["lis_baja_pct"]),
        "planted_label": None,
    })
    out = out[out["covered_m2"].notna() | out["total_m2"].notna()]
    return out.replace({np.nan: None}).reset_index(drop=True).pipe(_restore_dtypes)


def _restore_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    for c in ["lat", "lng", "price_usd", "expenses_ars", "covered_m2", "total_m2", "price_drop_pct"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["rooms", "bedrooms", "bathrooms", "age_years"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    return df


def load(folder: str | Path) -> pd.DataFrame:
    return normalize(read_raw(folder))
