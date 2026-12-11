import pandas as pd

from radar.clean import add_derived


def _frame(**overrides):
    row = dict(id="1", source="t", url=None, property_type="Departamento", neighborhood="Palermo",
               sub_neighborhood=None, address=None, lat=None, lng=None, price_usd=150_000.0, expenses_ars=None,
               covered_m2=50.0, total_m2=60.0, rooms=2, bedrooms=1, bathrooms=1, parking=0, age_years=30,
               orientation=None, amenities=["balcon"], description="", published_on=None,
               price_drop_pct=None, planted_label=None)
    row.update(overrides)
    return pd.DataFrame([row])


def test_price_per_m2_uses_homogenized_surface():
    d = add_derived(_frame())
    assert d.loc[0, "m2"] == 53.0
    assert round(d.loc[0, "price_m2"]) == 2830


def test_flags_typos_as_suspicious():
    assert add_derived(_frame(price_usd=1_500.0)).loc[0, "suspicious"]


def test_special_sale_detected():
    d = add_derived(_frame(description="Venta de la nuda propiedad con usufructo vitalicio"))
    assert d.loc[0, "special_sale"]


def test_caveats_and_credit_negation():
    d = add_derived(_frame(description="No apto crédito. Primer piso por escalera. A reciclar."))
    assert not d.loc[0, "kw_credit"]
    assert set(d.loc[0, "caveats"]) == {"no_credit", "stairs", "to_refurbish"}


def test_pre_construction_with_delivery_date():
    d = add_derived(_frame(description="Departamento en desarrollo, entrega prevista 2028"))
    assert d.loc[0, "kw_pre_construction"]
