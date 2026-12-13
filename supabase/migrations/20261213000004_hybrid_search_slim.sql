-- hybrid_search v2: the filtered set carries only the columns used for ranking (was l.*), so unfiltered
-- queries no longer spill to disk and stay well under the anon role's 3 s statement timeout.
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
with filtered as not materialized (  -- inlined into each branch, so every branch can use its own index
  select l.id, l.fts, l.embedding, l.opportunity_score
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
  select id, row_number() over (order by rank desc) as rank_ix
  from (
    select f.id, ts_rank_cd(f.fts, q.tsq) as rank
    from filtered f, q
    where q.tsq is not null and f.fts @@ q.tsq
    order by rank desc
    limit least(match_count, 50) * 4
  ) t
),
semantic as (
  -- ORDER BY distance + LIMIT directly on the (inlined) filtered scan lets Postgres use the HNSW index.
  select id, row_number() over (order by dist) as rank_ix
  from (
    select f.id, f.embedding operator(extensions.<=>) query_embedding as dist
    from filtered f
    where query_embedding is not null and f.embedding is not null
    order by f.embedding operator(extensions.<=>) query_embedding
    limit least(match_count, 50) * 4
  ) t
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
  select * from (
    select f.id, f.opportunity_score / 100.0, null::bigint, null::bigint
    from filtered f
    where (select tsq from q) is null and query_embedding is null
    order by f.opportunity_score desc
    limit least(match_count, 50)
  ) t
)
select to_jsonb(l) - 'embedding' - 'fts' as listing, r.score, r.full_text_rank, r.semantic_rank
from ranked r
join public.listings l on l.id = r.id
order by r.score desc, l.opportunity_score desc
limit least(match_count, 50);
$$;

grant execute on function public.hybrid_search to anon, authenticated;

-- pgvector >= 0.8: keep scanning the HNSW index until enough rows pass the filters (older versions lack the setting).
do $$
begin
  if (select string_to_array(extversion, '.')::int[] >= array[0, 8, 0] from pg_extension where extname = 'vector') then
    execute 'alter function public.hybrid_search set hnsw.iterative_scan = relaxed_order';
  end if;
end $$;
