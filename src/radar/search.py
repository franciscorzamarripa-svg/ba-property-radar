"""Hybrid search client: structured filters + full-text + semantic similarity, fused in Postgres.

Two interchangeable backends call the same SQL function (`public.hybrid_search`):
- PostgresBackend: direct connection (local development, tests, batch jobs);
- RestBackend: Supabase REST API with the public (publishable) key, read-only thanks to row level security.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from radar.embeddings import Embedder, to_pgvector

Signal = Literal["strong", "possible", "market", "overpriced", "special_sale"]


class SearchFilters(BaseModel):
    """Hard constraints. The agent fills this from the user's question (stage 4)."""

    neighborhoods: list[str] | None = Field(default=None, description="Barrios, e.g. ['Palermo', 'Núñez']")
    sub_neighborhoods: list[str] | None = Field(default=None, description="e.g. ['Palermo Hollywood', 'Belgrano R']")
    property_types: list[Literal["Departamento", "PH", "Casa"]] | None = None
    min_price: float | None = Field(default=None, ge=0, description="USD")
    max_price: float | None = Field(default=None, ge=0, description="USD")
    min_rooms: int | None = Field(default=None, ge=1, description="ambientes")
    max_rooms: int | None = Field(default=None, ge=1)
    min_m2: float | None = Field(default=None, ge=0)
    max_m2: float | None = Field(default=None, ge=0)
    required_amenities: list[str] | None = Field(default=None, description="all of: balcon, terraza, pileta, ...")
    signals: list[Signal] | None = Field(default=None, description="e.g. ['strong', 'possible'] for opportunities")
    min_discount: float | None = Field(default=None, ge=0, le=0.9, description="0.15 = at least 15% below expected")
    exclude_caveats: list[str] | None = Field(default=None, description="e.g. ['pre_construction', 'no_credit']")


@dataclass
class SearchHit:
    listing: dict[str, Any]
    score: float
    full_text_rank: int | None
    semantic_rank: int | None

    @property
    def id(self) -> str:
        return self.listing["id"]


class Backend(Protocol):
    def rpc(self, function: str, params: dict[str, Any]) -> list[Any]: ...


_PG_TYPES = {
    "query_text": "text", "query_embedding": "extensions.vector", "match_count": "integer",
    "neighborhoods": "text[]", "sub_neighborhoods": "text[]", "property_types": "text[]",
    "min_price": "numeric", "max_price": "numeric", "min_rooms": "integer", "max_rooms": "integer",
    "min_m2": "numeric", "max_m2": "numeric", "required_amenities": "text[]", "signals": "text[]",
    "min_discount": "numeric", "exclude_caveats": "text[]", "full_text_weight": "double precision",
    "semantic_weight": "double precision", "rrf_k": "integer",
    "ids": "text[]", "neighborhood": "text", "property_type": "text", "rooms": "integer",
}


class PostgresBackend:
    def __init__(self, dsn: str):
        import psycopg  # optional dependency: pip install ".[db]"

        self._conn = psycopg.connect(dsn, autocommit=True)

    def rpc(self, function: str, params: dict[str, Any]) -> list[Any]:
        names = ", ".join(f"{k} => %({k})s::{_PG_TYPES[k]}" for k in params)
        with self._conn.cursor() as cur:
            cur.execute(f"select * from public.{function}({names})", params)
            cols = [d.name for d in cur.description]
            rows = cur.fetchall()
        if len(cols) == 1 and function == "get_listings":  # setof jsonb, same shape as the REST API returns
            return [r[0] for r in rows]
        return [_jsonable(dict(zip(cols, row, strict=True))) for row in rows]


class RestBackend:
    def __init__(self, url: str, key: str, timeout: float = 20.0):
        import httpx

        self._client = httpx.Client(
            base_url=url.rstrip("/") + "/rest/v1",
            headers={"apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            timeout=timeout,
        )

    def rpc(self, function: str, params: dict[str, Any]) -> list[Any]:
        r = self._client.post(f"/rpc/{function}", content=json.dumps(params, default=str))
        r.raise_for_status()
        return r.json()


def _jsonable(d: dict[str, Any]) -> dict[str, Any]:
    from decimal import Decimal

    return {k: float(v) if isinstance(v, Decimal) else v for k, v in d.items()}


def search(
    backend: Backend,
    query: str | None = None,
    filters: SearchFilters | None = None,
    k: int = 10,
    embedder: Embedder | None = None,
    semantic_weight: float = 1.0,
    full_text_weight: float = 1.0,
) -> list[SearchHit]:
    params: dict[str, Any] = {"match_count": k, "semantic_weight": semantic_weight, "full_text_weight": full_text_weight}
    if query and query.strip():
        params["query_text"] = query
        if embedder is not None:
            params["query_embedding"] = to_pgvector(embedder.embed([query])[0])
    if filters:
        params.update(filters.model_dump(exclude_none=True))
    rows = backend.rpc("hybrid_search", params)
    hits = []
    for r in rows:
        listing = r["listing"] if isinstance(r["listing"], dict) else json.loads(r["listing"])
        hits.append(SearchHit(listing, float(r["score"]), r.get("full_text_rank"), r.get("semantic_rank")))
    return hits
