import pytest
from pydantic import ValidationError

from radar.schema import Listing

BASE = dict(id="x", source="test", property_type="Departamento", neighborhood="Palermo", price_usd=150_000)


def test_effective_m2_discounts_uncovered_surface():
    listing = Listing(**BASE, covered_m2=50, total_m2=60)
    assert listing.effective_m2 == pytest.approx(53.0)


def test_needs_some_surface():
    with pytest.raises(ValidationError):
        Listing(**BASE)


def test_covered_cannot_exceed_total():
    with pytest.raises(ValidationError):
        Listing(**BASE, covered_m2=90, total_m2=60)


def test_rejects_coordinates_outside_buenos_aires():
    with pytest.raises(ValidationError):
        Listing(**BASE, covered_m2=50, lat=40.4, lng=-3.7)
