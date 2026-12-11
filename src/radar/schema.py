"""Data contract shared by every source (synthetic generator, private scraper adapter) and every consumer
(price model, search index, agent tools). One row = one listing for sale, prices in USD."""

from __future__ import annotations

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, Field, model_validator


class PropertyType(StrEnum):
    APARTMENT = "Departamento"
    PH = "PH"
    HOUSE = "Casa"


AMENITIES = ("balcon", "terraza", "jardin", "pileta", "parrilla", "gimnasio", "sum", "baulera", "seguridad", "amoblado")
ORIENTATIONS = ("Frente", "Contrafrente", "Lateral", "Interno")


class Listing(BaseModel):
    """A residential listing for sale, normalized."""

    id: str
    source: str = Field(description="'synthetic' or the private source name")
    url: str | None = None
    property_type: PropertyType
    neighborhood: str = Field(description="Official barrio, e.g. 'Palermo'")
    sub_neighborhood: str | None = Field(default=None, description="e.g. 'Palermo Hollywood', 'Belgrano R'")
    address: str | None = None
    lat: float | None = Field(default=None, ge=-35.0, le=-34.0)
    lng: float | None = Field(default=None, ge=-59.0, le=-58.0)

    price_usd: float = Field(gt=0)
    expenses_ars: float | None = Field(default=None, ge=0)

    covered_m2: float | None = Field(default=None, gt=0)
    total_m2: float | None = Field(default=None, gt=0)
    rooms: int | None = Field(default=None, ge=1, le=20, description="ambientes")
    bedrooms: int | None = Field(default=None, ge=0, le=15)
    bathrooms: int | None = Field(default=None, ge=0, le=10)
    parking: int = Field(default=0, ge=0, le=10)
    age_years: int | None = Field(default=None, ge=0, le=150, description="0 = brand new")
    orientation: str | None = None
    amenities: list[str] = Field(default_factory=list)

    description: str = ""
    published_on: date | None = None
    price_drop_pct: float | None = None

    # Ground truth, only known for synthetic data (used by evals).
    planted_label: str | None = Field(default=None, description="'underpriced' | 'overpriced' | 'special_sale' | None")

    @model_validator(mode="after")
    def _check_surface(self) -> Listing:
        if self.covered_m2 is None and self.total_m2 is None:
            raise ValueError("a listing needs covered_m2 or total_m2")
        if self.covered_m2 and self.total_m2 and self.covered_m2 > self.total_m2 * 1.05:
            raise ValueError("covered_m2 cannot exceed total_m2")
        return self

    @property
    def effective_m2(self) -> float:
        """Homogenized surface: covered + 30% of uncovered (terraces and gardens are worth less than indoor m²)."""
        if self.covered_m2 and self.total_m2:
            return self.covered_m2 + 0.3 * max(self.total_m2 - self.covered_m2, 0)
        return float(self.covered_m2 or self.total_m2)  # type: ignore[arg-type]


LISTING_COLUMNS = list(Listing.model_fields)
