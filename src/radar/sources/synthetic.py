"""Synthetic listings that look and behave like the real market, generated from aggregates only.

Prices come from the calibrated log-linear model plus realistic noise. A known share of listings is planted
as underpriced or overpriced, and a few are "special sales" (bare ownership, auctions) whose low price is NOT
an opportunity. Those labels are the ground truth the evals use to measure the opportunity detector."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from radar.schema import AMENITIES

DEFAULT_CALIBRATION = Path(__file__).resolve().parents[3] / "data" / "calibration" / "calibration.json"
SOURCE = "synthetic"
# Scales the calibrated residual spread so the price model's error on synthetic data matches its error on real
# listings (median absolute error ~12%). Checked by tests/test_synthetic.py.
NOISE_SCALE = 0.72

STREETS = {
    "Palermo": ["Thames", "Gorriti", "Honduras", "El Salvador", "Costa Rica", "Nicaragua", "Guatemala", "Paraguay",
                "Charcas", "Soler", "Arenales", "Av. Santa Fe", "Av. Córdoba", "Av. Scalabrini Ortiz", "Malabia",
                "Armenia", "Gurruchaga", "Fitz Roy", "Bonpland", "Humboldt", "Ugarteche", "Cabello", "Juncal",
                "Av. del Libertador", "Báez", "Arévalo"],
    "Belgrano": ["Av. Cabildo", "Juramento", "Mendoza", "Olazábal", "Monroe", "Sucre", "Echeverría",
                 "11 de Septiembre", "Arcos", "Cuba", "Vuelta de Obligado", "Amenábar", "Zapiola", "La Pampa",
                 "Virrey del Pino", "Moldes"],
    "Núñez": ["Av. Cabildo", "Crisólogo Larralde", "Manuela Pedraza", "Ramallo", "Vuelta de Obligado", "Arcos",
              "Cuba", "O'Higgins", "Grecia", "Av. del Libertador", "Iberá", "Correa"],
    "Saavedra": ["Av. García del Río", "Crisólogo Larralde", "Pinto", "Ruiz Huidobro", "Paroissien", "Melián",
                 "Av. Ricardo Balbín", "Deheza", "Conde"],
}
AMENITY_TEXT = {
    "balcon": "balcón", "terraza": "terraza propia", "jardin": "jardín", "pileta": "pileta",
    "parrilla": "parrilla", "gimnasio": "gimnasio", "sum": "SUM", "baulera": "baulera",
    "seguridad": "seguridad 24 hs", "amoblado": "se vende amoblado",
}
OPENERS = {
    "m": ["Excelente", "Muy lindo", "Amplio", "Luminoso", "Impecable", "Cómodo", "Hermoso"],
    "f": ["Excelente", "Muy linda", "Amplia", "Luminosa", "Impecable", "Cómoda", "Hermosa"],
}
CLOSERS = ["Ideal vivienda o inversión.", "Excelente ubicación, cerca de transporte y comercios.",
           "Muy buena distribución.", "Para entrar a vivir.", "Consulte por más fotos.", ""]
KEYWORD_TEXT = {
    "kw_to_refurbish": "A reciclar, ideal para darle tu estilo.",
    "kw_refurbished": "Totalmente reciclado a nuevo.",
    "kw_credit": "Apto crédito.",
    "kw_no_credit": "No apto crédito.",
    "kw_pre_construction": "Unidad en pozo, entrega prevista en 2028.",
    "kw_stairs": "Primer piso por escalera.",
    "kw_ground_floor": "Ubicado en planta baja con patio.",
    "kw_financing": "Forma de pago: anticipo y saldo en cuotas.",
}
SPECIAL_SALE_TEXT = ["Venta de la nuda propiedad con reserva de usufructo vitalicio. Solo inversores.",
                     "Subasta judicial. Se vende en el estado en que se encuentra.",
                     "Se vende con inquilino, contrato vigente hasta 2028."]


def load_calibration(path: str | Path | None = None) -> dict:
    return json.loads(Path(path or DEFAULT_CALIBRATION).read_text(encoding="utf-8"))


def _pick(rng: np.random.Generator, shares: dict[str, float]) -> str:
    keys = list(shares)
    p = np.array([shares[k] for k in keys], dtype=float)
    return keys[rng.choice(len(keys), p=p / p.sum())]


def _age_bucket(age: int | None) -> str:
    if age is None:
        return "unknown"
    if age == 0:
        return "new"
    return "1-15" if age <= 15 else "16-40" if age <= 40 else "40+"


def generate(
    n: int = 30_000,
    seed: int = 42,
    calibration: dict | None = None,
    underpriced_rate: float = 0.04,
    overpriced_rate: float = 0.03,
    special_sale_rate: float = 0.01,
) -> pd.DataFrame:
    cal = calibration or load_calibration()
    rng = np.random.default_rng(seed)
    pm, em = cal["price_model"], cal["expenses_model"]
    coefs = pm["coefs"]
    area_shares = {a: v["share"] for a, v in cal["areas"].items()}
    type_shares = {t: v["share"] for t, v in cal["types"].items()}
    today = date(2026, 12, 1)
    rows = []
    for i in range(n):
        area = _pick(rng, area_shares)
        a = cal["areas"][area]
        neighborhood = a["neighborhood"]
        ptype = _pick(rng, type_shares)
        t = cal["types"][ptype]
        rooms = int(_pick(rng, t["rooms"]))
        mu, sd = t["log_m2_by_rooms"].get(str(rooms)) or list(t["log_m2_by_rooms"].values())[-1]
        covered = float(np.clip(np.exp(rng.normal(mu, sd)), 18, 900).round())
        total = covered
        if rng.random() < t["uncovered_rate"]:
            total = float(round(covered * (1 + rng.exponential(t["uncovered_ratio_median"]))))
        age = None
        if rng.random() > cal["age_unknown_rate"]:
            age = int(_pick(rng, cal["age_hist_5y"])) + int(rng.integers(0, 5))
            age = 0 if age < 1 and rng.random() < 0.7 else max(age, 0)
        bucket = _age_bucket(age)
        amen_rates = cal["amenities_by_age"].get(bucket) or cal["amenities_by_age"]["unknown"]
        amenities = [x for x in AMENITIES if rng.random() < amen_rates[x]]
        orientation = _pick(rng, cal["orientation"]) if ptype != "Casa" else None
        parking = int(rng.random() < a["parking_rate"])
        keywords = {k: bool(rng.random() < r) for k, r in cal["keyword_rates"].items()}
        if keywords["kw_credit"] and keywords["kw_no_credit"]:
            keywords["kw_credit"] = False
        if keywords["kw_to_refurbish"] and keywords["kw_refurbished"]:
            keywords["kw_refurbished"] = False
        if age == 0:
            keywords["kw_to_refurbish"] = False
        if age:  # an existing building cannot be pre-construction
            keywords["kw_pre_construction"] = False

        m2 = covered + 0.3 * (total - covered)
        log_pm2 = (
            pm["intercept"]
            + coefs.get(f"area_{area}", 0)
            + coefs.get(f"property_type_{ptype}", 0)
            + coefs.get(f"age_bucket_{bucket}", 0)
            + coefs.get(f"orientation_{orientation or 'none'}", 0)
            + coefs["log_m2"] * (np.log(m2) - pm["log_m2_mean"])
            + coefs["parking"] * parking
            + sum(coefs[f"has_{x}"] for x in amenities)
            + sum(coefs[k] for k, on in keywords.items() if on)
        )
        # Heavy-ish tails like the real market (Student-t noise scaled to the calibrated spread).
        log_pm2 += pm["resid_sigma"] * rng.standard_t(6) * NOISE_SCALE

        label = None
        u = rng.random()
        if u < underpriced_rate:
            label, factor = "underpriced", rng.uniform(0.60, 0.78)
        elif u < underpriced_rate + overpriced_rate:
            label, factor = "overpriced", rng.uniform(1.35, 1.70)
        elif u < underpriced_rate + overpriced_rate + special_sale_rate:
            label, factor = "special_sale", rng.uniform(0.45, 0.65)
        else:
            factor = 1.0
        price = float(np.exp(log_pm2) * m2 * factor)
        price = round(price, -3) if price > 100_000 else round(price, -2)

        expenses = None
        if rng.random() > em["missing_rate"]:
            b = em["beta"]
            expenses = float(round(np.exp(b[0] + b[1] * np.log(m2) + b[2] * len(amenities)
                                          + rng.normal(0, em["sigma"] * 0.6)), -3))

        street = rng.choice(STREETS.get(neighborhood, sum(STREETS.values(), [])))
        address = f"{street} {int(rng.integers(5, 60)) * 100 + int(rng.integers(0, 10)) * 10}"
        lat = float(np.clip(rng.normal(*a["lat"]), -34.70, -34.52))
        lng = float(np.clip(rng.normal(*a["lng"]), -58.53, -58.35))

        rows.append({
            "id": f"syn-{i:06d}",
            "source": SOURCE,
            "url": None,
            "property_type": ptype,
            "neighborhood": neighborhood,
            "sub_neighborhood": area if area != neighborhood else None,
            "address": address,
            "lat": round(lat, 5),
            "lng": round(lng, 5),
            "price_usd": price,
            "expenses_ars": expenses,
            "covered_m2": covered,
            "total_m2": total,
            "rooms": rooms,
            "bedrooms": max(rooms - 1, 0),
            "bathrooms": int(np.clip(1 + (rooms >= 3) + (rooms >= 5) + (rng.random() < 0.2 * rooms / 3), 1, 5)),
            "parking": parking,
            "age_years": age,
            "orientation": orientation,
            "amenities": amenities,
            "description": _describe(rng, ptype, rooms, covered, total, area, address, age, orientation,
                                     amenities, parking, keywords, label),
            "published_on": today - timedelta(days=int(rng.integers(0, 120))),
            "price_drop_pct": float(rng.choice([5, 8, 10])) if rng.random() < 0.02 else None,
            "planted_label": label,
        })
    df = pd.DataFrame(rows)
    for c in ["rooms", "bedrooms", "bathrooms", "age_years"]:
        df[c] = df[c].astype("Int64")
    return df


def _describe(rng, ptype, rooms, covered, total, area, address, age, orientation, amenities, parking, keywords,
              label) -> str:
    noun = {"Departamento": "departamento", "PH": "PH", "Casa": "casa"}[ptype]
    gender = "f" if ptype == "Casa" else "m"
    amb = "monoambiente" if rooms == 1 else f"{rooms} ambientes"
    parts = [f"{rng.choice(OPENERS[gender])} {noun} de {amb} en {area}, sobre {address.rsplit(' ', 1)[0]}."]
    surf = f"{covered:.0f} m² cubiertos"
    if total > covered:
        surf += f" y {total - covered:.0f} m² descubiertos"
    parts.append(f"Superficie: {surf}.")
    if orientation:
        parts.append(f"Disposición {orientation.lower()}.")
    if age == 0:
        parts.append("A estrenar.")
    elif age:
        parts.append(f"{'Construcción' if ptype == 'Casa' else 'Edificio'} de {age} años.")
    if amenities:
        parts.append("Cuenta con " + ", ".join(AMENITY_TEXT[a] for a in amenities) + ".")
    if parking:
        parts.append("Cochera fija incluida.")
    parts += [KEYWORD_TEXT[k] for k, on in keywords.items() if on]
    if label == "special_sale":
        parts.append(str(rng.choice(SPECIAL_SALE_TEXT)))
    parts.append(str(rng.choice(CLOSERS)))
    return " ".join(p for p in parts if p)
