-- Listings table with Spanish full-text search, pgvector embeddings and a hybrid search function (RRF).

create schema if not exists extensions;
create extension if not exists vector with schema extensions;
create extension if not exists unaccent with schema extensions;

-- Spanish stemming that ignores accents: "balcon" matches "balcón", "nunez" matches "Núñez".
do $$
begin
  if not exists (select 1 from pg_ts_config where cfgname = 'es_unaccent') then
    create text search configuration public.es_unaccent (copy = pg_catalog.spanish);
    alter text search configuration public.es_unaccent
      alter mapping for hword, hword_part, word with extensions.unaccent, spanish_stem;
  end if;
end $$;

create table if not exists public.listings (
  id                 text primary key,
  source             text not null,
  url                text,
  property_type      text not null,
  neighborhood       text not null,
  sub_neighborhood   text,
  address            text,
  lat                double precision,
  lng                double precision,
  price_usd          numeric not null check (price_usd > 0),
  expenses_ars       numeric,
  covered_m2         numeric,
  total_m2           numeric,
  m2                 numeric not null,
  m2_verified        boolean not null default false,
  rooms              smallint,
  bedrooms           smallint,
  bathrooms          smallint,
  parking            smallint not null default 0,
  age_years          smallint,
  orientation        text,
  amenities          text[] not null default '{}',
  description        text not null default '',
  published_on       date,
  price_drop_pct     numeric,
  price_m2           numeric,
  expected_m2        numeric,
  expected_price_usd numeric,
  discount_model     numeric,
  z_model            numeric,
  comps_n            integer,
  comps_median_m2    numeric,
  discount_comps     numeric,
  z_comps            numeric,
  signal             text,
  opportunity_score  smallint not null default 0,
  confidence         text,
  caveats            text[] not null default '{}',
  special_sale       boolean not null default false,
  suspicious         boolean not null default false,
  planted_label      text,
  embedding          extensions.vector(384),
  fts                tsvector generated always as (
    setweight(to_tsvector('public.es_unaccent'::regconfig,
      coalesce(property_type, '') || ' ' || coalesce(neighborhood, '') || ' ' || coalesce(sub_neighborhood, '')), 'A')
    || setweight(to_tsvector('public.es_unaccent'::regconfig, coalesce(description, '')), 'B')
  ) stored,
  loaded_at          timestamptz not null default now()
);

create index if not exists listings_fts_idx on public.listings using gin (fts);
create index if not exists listings_embedding_idx on public.listings
  using hnsw (embedding extensions.vector_cosine_ops);
create index if not exists listings_filter_idx on public.listings (neighborhood, property_type, rooms, price_usd);
create index if not exists listings_score_idx on public.listings (opportunity_score desc);

-- Read-only public access: the table only ever holds synthetic or aggregated data.
alter table public.listings enable row level security;
do $$
begin
  if not exists (select 1 from pg_policies where tablename = 'listings' and policyname = 'listings are readable by everyone') then
    create policy "listings are readable by everyone" on public.listings for select to anon, authenticated using (true);
  end if;
end $$;

-- Hybrid search: full-text and semantic rankings fused with Reciprocal Rank Fusion, after hard filters.
-- Either query may be empty: with neither, results are ordered by opportunity score.
create or replace function public.hybrid_search(
  query_text          text default null,
  query_embedding     extensions.vector(384) default null,
  match_count         integer default 10,
  neighborhoods       text[] default null,
  sub_neighborhoods   text[] default null,
  property_types      text[] default null,
  min_price           numeric default null,
  max_price           numeric default null,
  min_rooms           integer default null,
  max_rooms           integer default null,
  min_m2              numeric default null,
  max_m2              numeric default null,
  required_amenities  text[] default null,
  signals             text[] default null,
  min_discount        numeric default null,   -- e.g. 0.15 = at least 15% below the model's expected price
  exclude_caveats     text[] default null,
  full_text_weight    double precision default 1.0,
  semantic_weight     double precision default 1.0,
  rrf_k               integer default 50
)
returns table (listing jsonb, score double precision, full_text_rank bigint, semantic_rank bigint)
language sql stable
set search_path = ''
as $$
with filtered as (
  select l.*
  from public.listings l
  where not l.suspicious
    and (neighborhoods is null or l.neighborhood = any(neighborhoods))
    and (sub_neighborhoods is null or l.sub_neighborhood = any(sub_neighborhoods))
    and (property_types is null or l.property_type = any(property_types))
    and (min_price is null or l.price_usd >= min_price)
    and (max_price is null or l.price_usd <= max_price)
    and (min_rooms is null or l.rooms >= min_rooms)
    and (max_rooms is null or l.rooms <= max_rooms)
    and (min_m2 is null or l.m2 >= min_m2)
    and (max_m2 is null or l.m2 <= max_m2)
    and (required_amenities is null or l.amenities @> required_amenities)
    and (signals is null or l.signal = any(signals))
    and (min_discount is null or l.discount_model <= -min_discount)
    and (exclude_caveats is null or not (l.caveats && exclude_caveats))
),
q as (
  -- Any word may match ("or"), so long conversational queries still find candidates; more matches rank higher.
  select case when coalesce(trim(query_text), '') = '' then null
         else websearch_to_tsquery('public.es_unaccent'::regconfig,
                regexp_replace(trim(query_text), '\s+', ' or ', 'g')) end as tsq
),
full_text as (
  select f.id, row_number() over (order by ts_rank_cd(f.fts, q.tsq) desc) as rank_ix
  from filtered f, q
  where q.tsq is not null and f.fts @@ q.tsq
  order by rank_ix
  limit least(match_count, 50) * 4
),
semantic as (
  select f.id, row_number() over (order by f.embedding operator(extensions.<=>) query_embedding) as rank_ix
  from filtered f
  where query_embedding is not null and f.embedding is not null
  order by rank_ix
  limit least(match_count, 50) * 4
),
fused as (
  select coalesce(ft.id, s.id) as id,
         coalesce(1.0 / (rrf_k + ft.rank_ix), 0.0) * full_text_weight
       + coalesce(1.0 / (rrf_k + s.rank_ix), 0.0) * semantic_weight as score,
         ft.rank_ix as full_text_rank,
         s.rank_ix as semantic_rank
  from full_text ft
  full outer join semantic s on ft.id = s.id
),
ranked as (
  select id, score, full_text_rank, semantic_rank from fused
  union all
  -- No query at all: pure filter search, best opportunities first.
  select f.id, f.opportunity_score / 100.0, null, null
  from filtered f
  where (select tsq from q) is null and query_embedding is null
)
select to_jsonb(l) - 'embedding' - 'fts' as listing, r.score, r.full_text_rank, r.semantic_rank
from ranked r
join public.listings l on l.id = r.id
order by r.score desc, l.opportunity_score desc
limit least(match_count, 50);
$$;

grant execute on function public.hybrid_search to anon, authenticated;
