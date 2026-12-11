"""Tools and MCP server against a real Postgres (same setup as test_search: RADAR_TEST_DB_URL)."""

import json
import os

import anyio
import pytest

from radar.embeddings import HashingEmbedder
from radar.search import SearchFilters
from radar.tools import PropertySpec, Radar

DSN = os.environ.get("RADAR_TEST_DB_URL")
pytestmark = pytest.mark.skipif(not DSN, reason="set RADAR_TEST_DB_URL to a Postgres with pgvector")


@pytest.fixture(scope="module")
def radar_tools(backend):  # `backend` fixture (migrations + data) comes from test_search via conftest
    from radar.model import score
    from radar.sources.synthetic import generate

    _, model, _ = score(generate(n=3000, seed=5), folds=3)
    return Radar(backend, HashingEmbedder(), model=model)


def test_search_returns_compact_results(radar_tools):
    out = radar_tools.search_listings("balcón luminoso", SearchFilters(neighborhoods=["Belgrano"]), limit=5)
    assert 0 < out["count"] <= 5
    r = out["results"][0]
    assert {"id", "summary", "price_usd", "signal", "caveats", "match"} <= set(r)
    assert "Belgrano" in r["summary"] or r["summary"].endswith(("Belgrano R", "Belgrano C", "Belgrano Chico"))


def test_search_with_impossible_filters_explains(radar_tools):
    out = radar_tools.search_listings(None, SearchFilters(max_price=1000), limit=5)
    assert out["count"] == 0 and "relax" in out["note"].lower()


def test_get_listing_explains_valuation(radar_tools):
    first = radar_tools.search_listings(None, SearchFilters(signals=["strong"]), limit=1)["results"][0]
    detail = radar_tools.get_listing(first["id"])
    assert "Signal: strong" in detail["explanation"] and "expects about USD" in detail["explanation"]
    assert radar_tools.get_listing("does-not-exist") == {"error": "listing 'does-not-exist' not found"}


def test_compare_and_stats(radar_tools):
    ids = [r["id"] for r in radar_tools.search_listings(None, None, limit=3)["results"]]
    cmp = radar_tools.compare_listings([*ids, "missing-id"])
    assert len(cmp["listings"]) == 3 and cmp["missing"] == ["missing-id"]
    stats = radar_tools.neighborhood_stats("Palermo", "Departamento")
    assert stats["areas"] and all(a["listings"] >= 5 for a in stats["areas"])


def test_estimate_price_is_sensible(radar_tools):
    small = radar_tools.estimate_price(PropertySpec(neighborhood="Palermo", covered_m2=40, rooms=2))
    big = radar_tools.estimate_price(PropertySpec(neighborhood="Palermo", covered_m2=120, rooms=4, parking=True))
    assert 60_000 < small["expected_price_usd"] < 250_000
    assert big["expected_price_usd"] > 2 * small["expected_price_usd"]
    lo, hi = small["typical_range_usd"]
    assert lo < small["expected_price_usd"] < hi


def test_mcp_server_lists_and_calls_tools(radar_tools, monkeypatch):
    from mcp.client.client import Client

    from radar import mcp_server

    monkeypatch.setattr(mcp_server, "radar", lambda: radar_tools)

    async def run():
        async with Client(mcp_server.mcp) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            assert set(tools) == {"search_listings", "get_listing", "compare_listings", "neighborhood_stats", "estimate_price"}
            assert all(t.annotations.read_only_hint for t in tools.values())
            res = await client.call_tool("search_listings", {"query": "pileta", "filters": {"max_price": 300000}, "limit": 3})
            assert not res.is_error
            payload = res.structured_content or json.loads(res.content[0].text)
            assert payload["count"] <= 3
            bad = await client.call_tool("search_listings", {"limit": 500})
            assert bad.is_error  # validation happens before touching the database

    anyio.run(run)
