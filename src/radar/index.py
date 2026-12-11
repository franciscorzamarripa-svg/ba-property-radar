"""Build the search index: scored listings -> text for embedding -> rows ready for Postgres.

Rows can be written straight to Postgres (`load_postgres`, for local development and tests) or sent to the
`ingest` edge function in batches (`load_edge`, used by the scheduled GitHub Action). The edge function accepts
GitHub's OIDC token for this repository, so no database password or API key is stored anywhere."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from radar.embeddings import Embedder, to_pgvector

AMENITY_ES = {
    "balcon": "balcón", "terraza": "terraza", "jardin": "jardín", "pileta": "pileta", "parrilla": "parrilla",
    "gimnasio": "gimnasio", "sum": "SUM", "baulera": "baulera", "seguridad": "seguridad", "amoblado": "amoblado",
}
TABLE_COLUMNS = [
    "id", "source", "url", "property_type", "neighborhood", "sub_neighborhood", "address", "lat", "lng",
    "price_usd", "expenses_ars", "covered_m2", "total_m2", "m2", "m2_verified", "rooms", "bedrooms", "bathrooms",
    "parking", "age_years", "orientation", "amenities", "description", "published_on", "price_drop_pct",
    "price_m2", "expected_m2", "expected_price_usd", "discount_model", "z_model", "comps_n", "comps_median_m2",
    "discount_comps", "z_comps", "signal", "opportunity_score", "confidence", "caveats", "special_sale",
    "suspicious", "planted_label",
]


def document_text(r: pd.Series) -> str:
    """What the embedding sees: the structured facts in words, then the description."""
    area = r["sub_neighborhood"] if isinstance(r["sub_neighborhood"], str) else r["neighborhood"]
    rooms = "monoambiente" if r["rooms"] == 1 else f"{r['rooms']} ambientes" if pd.notna(r["rooms"]) else ""
    amen = ", ".join(AMENITY_ES.get(a, a) for a in (r["amenities"] if isinstance(r["amenities"], list | np.ndarray) else []))
    head = f"{r['property_type']} {rooms} en {area}, {r['neighborhood']}. {r['m2']:.0f} m²."
    if amen:
        head += f" Con {amen}."
    return f"{head} {r['description']}"[:1200]


def _clean(v: Any) -> Any:
    if isinstance(v, np.ndarray):
        return [_clean(x) for x in v.tolist()]
    if isinstance(v, list):
        return [_clean(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if v is pd.NA or v is pd.NaT or v is None:
        return None
    if isinstance(v, pd.Timestamp | date):
        return v.isoformat()[:10]
    return v


def rows_with_embeddings(scored: pd.DataFrame, embedder: Embedder, batch: int = 2048) -> Iterator[dict[str, Any]]:
    df = scored[TABLE_COLUMNS].reset_index(drop=True)
    for start in range(0, len(df), batch):
        chunk = df.iloc[start : start + batch]
        vecs = embedder.embed([document_text(r) for _, r in chunk.iterrows()])
        for (_, r), v in zip(chunk.iterrows(), vecs, strict=True):
            row = {c: _clean(r[c]) for c in TABLE_COLUMNS}
            for c in ("rooms", "bedrooms", "bathrooms", "parking", "age_years", "comps_n", "opportunity_score"):
                if row[c] is not None:
                    row[c] = int(row[c])
            row["embedding"] = to_pgvector(v)
            yield row


def load_postgres(rows: Iterator[dict[str, Any]], dsn: str, truncate: bool = False) -> int:
    import psycopg

    cols = [*TABLE_COLUMNS, "embedding"]
    n = 0
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        if truncate:
            cur.execute("truncate public.listings")
        cur.execute("create temp table _stage (like public.listings including defaults) on commit drop")
        cur.execute("alter table _stage drop column fts")
        with cur.copy(f"copy _stage ({', '.join(cols)}) from stdin") as cp:
            for row in rows:
                cp.write_row([_pg_value(row[c]) for c in cols])
                n += 1
        set_cols = ", ".join(f"{c} = excluded.{c}" for c in cols if c != "id")
        cur.execute(
            f"insert into public.listings ({', '.join(cols)}) select {', '.join(cols)} from _stage "
            f"on conflict (id) do update set {set_cols}, loaded_at = now()"
        )
        conn.commit()
    return n


def _pg_value(v: Any) -> Any:
    if isinstance(v, list):
        return "{" + ",".join(json.dumps(str(x)) for x in v) + "}"
    return v


def github_oidc_token(audience: str) -> str:
    """Mint a short-lived OIDC token inside GitHub Actions (needs `permissions: id-token: write`)."""
    import os

    import httpx

    url, bearer = os.environ.get("ACTIONS_ID_TOKEN_REQUEST_URL"), os.environ.get("ACTIONS_ID_TOKEN_REQUEST_TOKEN")
    if not url or not bearer:
        raise RuntimeError("not running in GitHub Actions with id-token: write permission")
    r = httpx.get(url, params={"audience": audience}, headers={"Authorization": f"Bearer {bearer}"}, timeout=30)
    r.raise_for_status()
    return r.json()["value"]


INGEST_AUDIENCE = "ba-property-radar-ingest"


def load_edge(rows: Iterator[dict[str, Any]], url: str, batch: int = 400, prune_source: str | None = None) -> int:
    """POST rows to the `ingest` edge function, authenticated with a GitHub OIDC token (no stored secret).
    With prune_source, rows of that source that this run did not send are deleted at the end."""
    import httpx

    endpoint = url.rstrip("/") + "/functions/v1/ingest"
    run_started_at = pd.Timestamp.now(tz="UTC").isoformat()
    n, buf = 0, []
    with httpx.Client(timeout=120) as client:

        def flush(final: bool = False) -> None:
            body: dict[str, Any] = {"rows": buf, "run_started_at": run_started_at}
            if final and prune_source:
                body["prune_source"] = prune_source
            headers = {"Authorization": f"Bearer {github_oidc_token(INGEST_AUDIENCE)}", "Content-Type": "application/json"}
            r = client.post(endpoint, headers=headers, content=json.dumps(body))
            if r.status_code >= 400:
                raise RuntimeError(f"ingest failed ({r.status_code}): {r.text[:300]}")
            if final:
                print("ingest:", r.json())

        for row in rows:
            buf.append(row)
            n += 1
            if len(buf) >= batch:
                flush()
                buf = []
        flush(final=True)
    return n
