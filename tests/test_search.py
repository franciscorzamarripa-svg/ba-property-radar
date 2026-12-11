"""Integration tests against a real Postgres with pgvector (CI service container, or RADAR_TEST_DB_URL locally).
They apply the same migration that runs on Supabase, load synthetic listings and query `hybrid_search`."""

import os

import pytest

from radar.embeddings import HashingEmbedder
from radar.search import SearchFilters, search

DSN = os.environ.get("RADAR_TEST_DB_URL")
pytestmark = pytest.mark.skipif(not DSN, reason="set RADAR_TEST_DB_URL to a Postgres with pgvector")


EMB = HashingEmbedder()


def test_filters_are_hard_constraints(backend):
    f = SearchFilters(neighborhoods=["Palermo"], max_price=200_000, min_rooms=2, property_types=["Departamento"])
    hits = search(backend, "luminoso con balcón", f, k=20, embedder=EMB)
    assert hits
    for h in hits:
        r = h.listing
        assert r["neighborhood"] == "Palermo" and r["price_usd"] <= 200_000 and r["rooms"] >= 2
        assert r["property_type"] == "Departamento"


def test_full_text_ignores_accents_and_uses_stems(backend):
    hits = search(backend, "balcon pileta", None, k=10, embedder=None)
    assert hits and all(h.full_text_rank is not None for h in hits)
    assert all("balc" in h.listing["description"].lower() or "pileta" in h.listing["description"].lower() for h in hits)


def test_hybrid_fuses_both_rankings(backend):
    hits = search(backend, "casa con jardín", None, k=10, embedder=EMB)
    assert any(h.full_text_rank and h.semantic_rank for h in hits)
    assert hits == sorted(hits, key=lambda h: -h.score)


def test_filter_only_search_returns_best_opportunities(backend):
    hits = search(backend, None, SearchFilters(signals=["strong"]), k=5)
    assert hits and all(h.listing["signal"] == "strong" for h in hits)
    scores = [h.listing["opportunity_score"] for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_caveats_can_be_excluded(backend):
    hits = search(backend, None, SearchFilters(exclude_caveats=["pre_construction", "financing"]), k=50)
    assert hits and not any({"pre_construction", "financing"} & set(h.listing["caveats"]) for h in hits)


def test_special_sales_never_reported_as_opportunities(backend):
    hits = search(backend, "nuda propiedad usufructo subasta", SearchFilters(signals=["strong", "possible"]), k=50)
    assert not any(h.listing["special_sale"] for h in hits)
