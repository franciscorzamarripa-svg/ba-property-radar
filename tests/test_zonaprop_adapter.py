"""The adapter is tested on a tiny hand-made file that mimics the scraper's format (no real data)."""

import pandas as pd

from radar.sources.zonaprop_csv import normalize

COLUMNS = ["precio_moneda", "precio_valor", "expensas", "m2_totales", "m2_cubiertos", "ambientes", "dormitorios",
           "banios", "cochera", "tipo_propiedad", "descripcion", "direccion", "barrio", "link", "id",
           "fecha_scraping", "amenities", "descripcion_larga", "lis_lat", "lis_lng", "lis_dir", "lis_sub",
           "lis_barrio", "lis_m2_tot", "lis_m2_cub", "lis_antig", "lis_disp", "lis_modificado", "lis_baja_pct",
           "lis_desc"]


def _row(**kw):
    base = dict.fromkeys(COLUMNS)
    base.update(precio_moneda="USD", precio_valor=180000, expensas=90000, m2_totales=70, ambientes=3, banios=1,
                tipo_propiedad="Departamento", descripcion="Lindo 3 amb con balcón", direccion="Calle Falsa 123",
                barrio="Núñez, Capital Federal", id=1,
                link="https://example.com/propiedades/clasificado/veclapin-venta-nunez-depto-1.html?x=1",
                fecha_scraping="2026-12-01", lis_lat=-34.55, lis_lng=-58.46, lis_barrio="Núñez",
                lis_m2_tot=70, lis_m2_cub=62, lis_antig=40, lis_disp="Frente", lis_modificado="2026-11-30T10:00")
    base.update(kw)
    return base


def test_normalize_keeps_residential_sales_in_usd():
    raw = pd.DataFrame([
        _row(),
        _row(id=2, precio_moneda="ARS"),                                                     # pesos -> out
        _row(id=3, link="https://example.com/propiedades/clasificado/veclocin-venta-of-3.html"),  # office -> out
        _row(id=4, link="https://example.com/propiedades/clasificado/alclapin-alquiler-4.html"),  # rent -> out
        _row(id=1, fecha_scraping="2026-12-02", precio_valor=175000),                         # newer snapshot wins
    ])
    out = normalize(raw)
    assert list(out["id"]) == ["zp-1"]
    r = out.iloc[0]
    assert r["price_usd"] == 175000
    assert r["covered_m2"] == 62 and r["total_m2"] == 70
    assert r["neighborhood"] == "Núñez"
    assert r["amenities"] == ["balcon"]
    assert "?" not in r["url"]


def test_brand_new_means_age_zero():
    out = normalize(pd.DataFrame([_row(lis_antig=None, lis_desc="Departamento a estrenar")]))
    assert out.iloc[0]["age_years"] == 0
