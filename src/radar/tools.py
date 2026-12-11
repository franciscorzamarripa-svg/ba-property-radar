"""The radar's capabilities as plain functions with typed inputs and compact, LLM-friendly outputs.

The MCP server (stage 3) and the agent (stage 4) both call these, so behaviour and validation live in one
place. Every output is a small dict: enough for a model to answer and cite, without dumping whole rows."""

from __future__ import annotations

import os
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from radar.clean import add_derived
from radar.embeddings import Embedder
from radar.model import PriceModel, score
from radar.search import Backend, SearchFilters, search

PUBLIC_SUPABASE_URL = "https://plftqnxmstdiemzoxcob.supabase.co"
PUBLIC_SUPABASE_KEY = "sb_publishable_E0lLMZoMevRyVizUTrAGzA_8MTgmyM8"  # read-only by row level security
MODEL_CACHE = Path(os.environ.get("RADAR_CACHE_DIR", Path.home() / ".cache" / "ba-property-radar")) / "price_model.pkl"
SIGNAL_TEXT = {
    "strong": "strong opportunity (model and comparables agree)",
    "possible": "possible opportunity",
    "market": "priced in line with the market",
    "overpriced": "overpriced",
    "special_sale": "special sale (bare ownership, auction or sitting tenant): not comparable",
}
CAVEAT_TEXT = {
    "pre_construction": "pre-construction / off-plan", "financing": "price includes installment financing",
    "no_credit": "not eligible for a mortgage", "stairs": "walk-up (no elevator)", "ground_floor": "ground floor",
    "professional": "professional use", "to_refurbish": "needs refurbishing",
}


class PropertySpec(BaseModel):
    """A property to value; it does not need to be listed."""

    neighborhood: str = Field(description="Barrio, e.g. 'Palermo', 'Belgrano', 'Núñez', 'Saavedra'")
    sub_neighborhood: str | None = Field(default=None, description="e.g. 'Palermo Hollywood', 'Belgrano R'")
    property_type: Literal["Departamento", "PH", "Casa"] = "Departamento"
    covered_m2: float = Field(gt=10, le=1500)
    uncovered_m2: float = Field(default=0, ge=0, le=2000, description="balconies, terraces, gardens")
    rooms: int = Field(ge=1, le=12, description="ambientes")
    bathrooms: int | None = Field(default=None, ge=1, le=8)
    parking: bool = False
    age_years: int | None = Field(default=None, ge=0, le=150)
    amenities: list[str] = Field(default_factory=list, description="balcon, terraza, jardin, pileta, parrilla, gimnasio, sum, ...")


def _brief(r: dict[str, Any]) -> dict[str, Any]:
    """Compact view of a listing for tool outputs."""
    out = {
        "id": r["id"],
        "summary": f"{r['property_type']} · {r['rooms']} amb · {float(r['m2']):.0f} m² · "
                   f"{r.get('sub_neighborhood') or r['neighborhood']}",
        "price_usd": r["price_usd"],
        "price_m2_usd": round(float(r["price_m2"])) if r.get("price_m2") else None,
        "expected_price_usd": r.get("expected_price_usd"),
        "discount_vs_expected": r.get("discount_model"),
        "signal": r.get("signal"),
        "opportunity_score": r.get("opportunity_score"),
        "confidence": r.get("confidence"),
        "caveats": [CAVEAT_TEXT.get(c, c) for c in (r.get("caveats") or [])],
        "address": r.get("address"),
    }
    if r.get("url"):
        out["url"] = r["url"]
    return out


class Radar:
    def __init__(self, backend: Backend, embedder: Embedder | None = None, model: PriceModel | None = None):
        self.backend = backend
        self.embedder = embedder
        self._model = model

    # ------------------------------------------------------------------ search
    def search_listings(self, query: str | None = None, filters: SearchFilters | None = None, limit: int = 8,
                        explain: bool = False) -> dict:
        """Hybrid search. `query` is free text (features, vibe); `filters` are hard constraints.
        `explain` adds a one-paragraph valuation explanation per result (used by the agent)."""
        limit = max(1, min(limit, 25))
        hits = search(self.backend, query, filters, k=limit, embedder=self.embedder)
        return {
            "count": len(hits),
            "results": [_brief(h.listing) | {"match": _match_reason(h)} | ({"why": _explain(h.listing)} if explain else {})
                        for h in hits],
            "note": None if hits else "No listings match. Try relaxing price, rooms or neighborhood filters.",
        }

    # ------------------------------------------------------------------ details
    def get_listing(self, listing_id: str) -> dict:
        rows = self.backend.rpc("get_listings", {"ids": [listing_id]})
        if not rows:
            return {"error": f"listing {listing_id!r} not found"}
        r = rows[0]
        return _brief(r) | {
            "description": r["description"],
            "covered_m2": r.get("covered_m2"), "total_m2": r.get("total_m2"), "m2_verified": r.get("m2_verified"),
            "bathrooms": r.get("bathrooms"), "parking": r.get("parking"), "age_years": r.get("age_years"),
            "orientation": r.get("orientation"), "amenities": r.get("amenities"), "expenses_ars": r.get("expenses_ars"),
            "published_on": r.get("published_on"), "explanation": _explain(r),
        }

    def compare_listings(self, listing_ids: list[str]) -> dict:
        ids = list(dict.fromkeys(listing_ids))[:6]
        rows = self.backend.rpc("get_listings", {"ids": ids})
        found = {r["id"] for r in rows}
        return {
            "listings": [_brief(r) | {"age_years": r.get("age_years"), "amenities": r.get("amenities"),
                                      "expenses_ars": r.get("expenses_ars")} for r in rows],
            "missing": [i for i in ids if i not in found],
            "cheapest_per_m2": min(rows, key=lambda r: float(r["price_m2"]))["id"] if rows else None,
            "best_opportunity": max(rows, key=lambda r: r.get("opportunity_score") or 0)["id"] if rows else None,
        }

    # ------------------------------------------------------------------ market
    def neighborhood_stats(self, neighborhood: str | None = None, property_type: str | None = None,
                           rooms: int | None = None) -> dict:
        params = {k: v for k, v in {"neighborhood": neighborhood, "property_type": property_type, "rooms": rooms}.items() if v}
        rows = self.backend.rpc("neighborhood_stats", params)
        if not rows:
            return {"error": "not enough listings for those filters (need at least 5)"}
        return {"filters": params, "areas": rows}

    # ------------------------------------------------------------------ valuation
    @cached_property
    def model(self) -> PriceModel:
        if self._model is not None:
            return self._model
        if MODEL_CACHE.exists():
            return PriceModel.load(MODEL_CACHE)
        from radar.sources.synthetic import generate

        _, model, _ = score(generate(n=30_000, seed=42))
        MODEL_CACHE.parent.mkdir(parents=True, exist_ok=True)
        model.save(MODEL_CACHE)
        return model

    def estimate_price(self, spec: PropertySpec) -> dict:
        row = {
            "id": "query", "source": "query", "url": None, "property_type": spec.property_type,
            "neighborhood": spec.neighborhood, "sub_neighborhood": spec.sub_neighborhood, "address": None,
            "lat": None, "lng": None, "price_usd": 1.0, "expenses_ars": None,
            "covered_m2": spec.covered_m2, "total_m2": spec.covered_m2 + spec.uncovered_m2, "rooms": spec.rooms,
            "bedrooms": max(spec.rooms - 1, 0), "bathrooms": spec.bathrooms, "parking": int(spec.parking),
            "age_years": spec.age_years, "orientation": None, "amenities": spec.amenities, "description": "",
            "published_on": None, "price_drop_pct": None, "planted_label": None,
        }
        df = add_derived(pd.DataFrame([row]))
        log_m2 = float(self.model.predict_log_m2(df)[0])
        sigma = float(self.model.sigma(df["m2"])[0])
        m2 = float(df["m2"].iat[0])
        known = spec.neighborhood in self.model.categories.get("neighborhood", [])
        return {
            "expected_price_usd": round(float(np.exp(log_m2) * m2), -3),
            "expected_price_m2_usd": round(float(np.exp(log_m2))),
            "typical_range_usd": [round(float(np.exp(log_m2 - sigma) * m2), -3), round(float(np.exp(log_m2 + sigma) * m2), -3)],
            "homogenized_m2": round(m2, 1),
            "note": "Range is ±1 typical deviation for this size."
                    + ("" if known else f" '{spec.neighborhood}' is outside the covered area; the estimate is unreliable."),
        }


def _match_reason(h) -> str:
    parts = []
    if h.full_text_rank:
        parts.append(f"keywords #{h.full_text_rank}")
    if h.semantic_rank:
        parts.append(f"meaning #{h.semantic_rank}")
    return ", ".join(parts) or "filters (sorted by opportunity score)"


def _explain(r: dict[str, Any]) -> str:
    sig = SIGNAL_TEXT.get(r.get("signal") or "", r.get("signal") or "")
    parts = [f"Signal: {sig}."]
    if r.get("expected_price_usd"):
        d = float(r.get("discount_model") or 0)
        parts.append(f"The price model expects about USD {float(r['expected_price_usd']):,.0f} "
                     f"({abs(d):.0%} {'below' if d < 0 else 'above'} that).")
    if r.get("comps_n") and r.get("comps_median_m2"):
        dc = float(r.get("discount_comps") or 0)
        parts.append(f"{int(r['comps_n'])} comparable listings have a median of USD {float(r['comps_median_m2']):,.0f}/m² "
                     f"(this one is {abs(dc):.0%} {'below' if dc < 0 else 'above'}).")
    if r.get("caveats"):
        parts.append("Caveats that may explain the price: " + ", ".join(CAVEAT_TEXT.get(c, c) for c in r["caveats"]) + ".")
    if not r.get("m2_verified"):
        parts.append("Covered surface is not verified, so the price per m² may be off.")
    return " ".join(parts)
