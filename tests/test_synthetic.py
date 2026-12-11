from radar.clean import validate
from radar.sources.synthetic import generate


def test_synthetic_respects_contract(synthetic_small):
    assert validate(synthetic_small, sample=None) == []


def test_reproducible():
    a, b = generate(n=50, seed=1), generate(n=50, seed=1)
    assert a.drop(columns=["amenities"]).equals(b.drop(columns=["amenities"]))


def test_planted_shares(synthetic_small):
    shares = synthetic_small["planted_label"].value_counts() / len(synthetic_small)
    assert 0.03 < shares["underpriced"] < 0.05
    assert 0.02 < shares["overpriced"] < 0.04


def test_descriptions_mention_special_sales(synthetic_small):
    special = synthetic_small[synthetic_small["planted_label"] == "special_sale"]
    assert special["description"].str.contains("nuda propiedad|Subasta|inquilino").all()
