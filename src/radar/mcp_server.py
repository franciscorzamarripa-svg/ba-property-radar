"""MCP server: exposes the radar to any MCP client (Claude Desktop, Cursor, the stage-4 agent).

    radar-mcp                       # stdio, reads the public Supabase project (read-only)
    RADAR_DB_URL=postgresql://...   # or point it at a local Postgres instead

All tools are read-only. Inputs are validated by Pydantic before anything reaches the database."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from radar.search import PostgresBackend, RestBackend, SearchFilters
from radar.tools import PUBLIC_SUPABASE_KEY, PUBLIC_SUPABASE_URL, PropertySpec, Radar

INSTRUCTIONS = """Buenos Aires property radar (Palermo, Belgrano, Núñez, Saavedra; listings for sale, prices in USD).
Use search_listings for any request to find properties: put hard constraints in filters and the rest of the
wish in query. Cite listing ids. A low price is only an opportunity when signal is 'strong' or 'possible';
always mention caveats. Data in the public demo is synthetic."""

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
mcp = MCPServer("ba-property-radar", instructions=INSTRUCTIONS, version="0.3.0")


@lru_cache(maxsize=1)
def radar() -> Radar:
    from radar.embeddings import get_embedder

    if os.environ.get("RADAR_DB_URL"):
        backend = PostgresBackend(os.environ["RADAR_DB_URL"])
    else:
        backend = RestBackend(os.environ.get("SUPABASE_URL", PUBLIC_SUPABASE_URL),
                              os.environ.get("SUPABASE_PUBLISHABLE_KEY", PUBLIC_SUPABASE_KEY))
    return Radar(backend, get_embedder(os.environ.get("RADAR_EMBEDDER", "fastembed")))


@mcp.tool(annotations=READ_ONLY)
def search_listings(
    query: Annotated[str | None, Field(description="Free-text wishes, Spanish or English: 'luminoso con balcón', 'quiet, for a family'")] = None,
    filters: Annotated[SearchFilters | None, Field(description="Hard constraints (neighborhood, price, rooms, signals...)")] = None,
    limit: Annotated[int, Field(ge=1, le=25)] = 8,
) -> dict:
    """Find listings for sale. Combines hard filters with keyword and semantic search; with no query, returns
    the best opportunities that match the filters."""
    return radar().search_listings(query, filters, limit)


@mcp.tool(annotations=READ_ONLY)
def get_listing(listing_id: Annotated[str, Field(description="Listing id from search results, e.g. 'syn-000123'")]) -> dict:
    """Full details of one listing plus a plain-language explanation of its valuation and caveats."""
    return radar().get_listing(listing_id)


@mcp.tool(annotations=READ_ONLY)
def compare_listings(listing_ids: Annotated[list[str], Field(min_length=2, max_length=6)]) -> dict:
    """Side-by-side comparison of 2 to 6 listings."""
    return radar().compare_listings(listing_ids)


@mcp.tool(annotations=READ_ONLY)
def neighborhood_stats(
    neighborhood: Annotated[str | None, Field(description="Barrio; omit to compare all barrios")] = None,
    property_type: Literal["Departamento", "PH", "Casa"] | None = None,
    rooms: Annotated[int | None, Field(ge=1, le=12)] = None,
) -> dict:
    """Market statistics: median price, USD/m² (median and quartiles), size, expenses and counts of
    opportunities, by sub-neighborhood (or by neighborhood when none is given)."""
    return radar().neighborhood_stats(neighborhood, property_type, rooms)


@mcp.tool(annotations=READ_ONLY)
def estimate_price(spec: PropertySpec) -> dict:
    """Expected market price of a property described by its features (it does not need to be listed)."""
    return radar().estimate_price(spec)


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()
