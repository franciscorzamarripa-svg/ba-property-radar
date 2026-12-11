-- Read-only helpers for the agent tools: fetch listings by id and neighborhood market statistics.

create or replace function public.get_listings(ids text[])
returns setof jsonb
language sql stable
set search_path = ''
as $$
  select to_jsonb(l) - 'embedding' - 'fts'
  from public.listings l
  where l.id = any(ids)
  order by array_position(ids, l.id);
$$;

-- Groups by sub-neighborhood when a neighborhood is given, otherwise by neighborhood.
create or replace function public.neighborhood_stats(
  neighborhood   text default null,
  property_type  text default null,
  rooms          integer default null
)
returns table (
  area text, listings bigint, median_price_usd numeric, median_price_m2 numeric, p25_price_m2 numeric,
  p75_price_m2 numeric, median_m2 numeric, median_expenses_ars numeric, opportunities bigint, overpriced bigint
)
language sql stable
set search_path = ''
as $$
  select
    case when neighborhood_stats.neighborhood is null then l.neighborhood
         else coalesce(l.sub_neighborhood, l.neighborhood) end as area,
    count(*),
    round(percentile_cont(0.5) within group (order by l.price_usd)::numeric, -3),
    round(percentile_cont(0.5) within group (order by l.price_m2)::numeric),
    round(percentile_cont(0.25) within group (order by l.price_m2)::numeric),
    round(percentile_cont(0.75) within group (order by l.price_m2)::numeric),
    round(percentile_cont(0.5) within group (order by l.m2)::numeric),
    round(percentile_cont(0.5) within group (order by l.expenses_ars)::numeric, -3),
    count(*) filter (where l.signal in ('strong', 'possible')),
    count(*) filter (where l.signal = 'overpriced')
  from public.listings l
  where not l.suspicious and not l.special_sale
    and (neighborhood_stats.neighborhood is null or l.neighborhood = neighborhood_stats.neighborhood)
    and (neighborhood_stats.property_type is null or l.property_type = neighborhood_stats.property_type)
    and (neighborhood_stats.rooms is null or l.rooms = neighborhood_stats.rooms)
  group by 1
  having count(*) >= 5
  order by 2 desc;
$$;

grant execute on function public.get_listings to anon, authenticated;
grant execute on function public.neighborhood_stats to anon, authenticated;
