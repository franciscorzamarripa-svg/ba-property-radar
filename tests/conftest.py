import os
from pathlib import Path

import pytest

from radar.sources.synthetic import generate

MIGRATIONS = sorted((Path(__file__).parents[1] / "supabase" / "migrations").glob("*.sql"))


@pytest.fixture(scope="session")
def synthetic_small():
    return generate(n=4000, seed=7)


@pytest.fixture(scope="session")
def backend():
    """Apply the Supabase migrations to RADAR_TEST_DB_URL and load synthetic listings (hashing embeddings)."""
    import psycopg

    from radar.embeddings import HashingEmbedder
    from radar.index import load_postgres, rows_with_embeddings
    from radar.model import score
    from radar.search import PostgresBackend

    dsn = os.environ["RADAR_TEST_DB_URL"]
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute("drop table if exists public.listings cascade")
        for role in ("anon", "authenticated", "service_role"):  # exist on Supabase, not on a plain Postgres
            conn.execute(f"do $$ begin create role {role} nologin; exception when duplicate_object then null; end $$")
        for m in MIGRATIONS:
            conn.execute(m.read_text())
    scored, _, _ = score(generate(n=2500, seed=11), folds=3)
    load_postgres(rows_with_embeddings(scored[~scored["suspicious"]], HashingEmbedder()), dsn, truncate=True)
    return PostgresBackend(dsn)
