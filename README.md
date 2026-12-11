# BA Property Radar

An agentic opportunity radar for the Buenos Aires real-estate market. It estimates what every listing *should*
cost, flags the ones priced well below that, and (in later stages) lets an AI agent answer questions like
*"2-room apartments in Núñez under USD 120k that are 15% below their expected price, and why"* with citations,
through a chat UI and an MCP server.

> **Live demo: [ba-property-radar.streamlit.app](https://ba-property-radar.streamlit.app)** (synthetic data).
>
> **Status: stages 1–4 of 6 done (price model, hybrid search, MCP server, agent).** See the [roadmap](#roadmap).

## Why synthetic data?

The project grew out of a private scraper that tracks ~22,000 listings for sale in Palermo, Belgrano, Núñez and
Saavedra every day. Scraped listings cannot be redistributed, so this repository ships:

- a **data contract** (`radar.schema.Listing`) that every source must satisfy;
- a **synthetic generator** whose parameters (`data/calibration/calibration.json`) are *aggregates only*
  (shares, medians, spreads and coefficients of a log-linear price model, every group ≥ 30 listings);
- a **private adapter** (`radar.sources.zonaprop_csv`) that maps the scraper's CSVs to the same contract.
  The scraper itself is not part of this repo.

The generator is validated against reality: the price model's error on synthetic data matches its error on
real listings.

| Dataset | Listings | Model R² (log) | Median abs. error | Within 20% |
|---|---|---|---|---|
| Real (private, Dec 2026) | 22,532 | 0.64 | 11.7% | 74% |
| Synthetic (this repo) | 30,000 | 0.52 | 11.4% | 74% |

## How the price model works

1. **Model view:** gradient boosting on log(USD/m²) with neighborhood, sub-neighborhood, type, homogenized
   surface (covered + 30% of uncovered), rooms, bathrooms, parking, age, expenses, amenities and description
   keywords. Each listing is scored out-of-fold, so its own price never leaks into its estimate. A ridge
   regression is the baseline it must beat (14.0% → 11.7% median error on real data).
2. **Comparables view:** median USD/m² of similar listings (same sub-neighborhood or neighborhood and type,
   ±25% surface, ±1 room).
3. **Signal:** discounts are measured in typical deviations *for that size* (a 250 m² unit varies more than a
   40 m² one). `strong` needs both views to agree.
4. **Caveats and traps:** description keywords that explain a low price (pre-construction, financing, no
   mortgage eligibility, walk-up, ground floor, needs refurbishing) are attached to every listing, and special
   sales (bare ownership, auctions, sitting tenants) are never reported as opportunities.

### Measured against ground truth

The generator plants underpriced and overpriced listings plus special-sale traps, so the detector can be
measured, not just eyeballed (30,000 synthetic listings, 4% planted underpriced):

| Rule | Precision | Recall |
|---|---|---|
| `strong` | 42% | 59% |
| `strong` or `possible` | 27% | 76% |
| Special sales reported as opportunities | 0 of 315 | |

Picking at random would give 4% precision. These numbers became a design decision: the original project
combined both views with OR, which flagged 28% of all listings at 13% precision, so both views now must agree.

## Hybrid search (Supabase)

`public.hybrid_search()` runs inside Postgres: hard filters (neighborhood, price, rooms, amenities, signal,
minimum discount, caveats to exclude) first, then two rankings fused with Reciprocal Rank Fusion:

- **Keywords:** Spanish full-text search that ignores accents (`balcon` finds "balcón") and matches stems.
- **Meaning:** cosine similarity on 384-d embeddings from a free multilingual model
  (`paraphrase-multilingual-MiniLM-L12-v2`, run locally with fastembed: no API key, no cost), HNSW index.

With no text query it returns the best opportunities that pass the filters. The table is public but read-only
(row level security); writes only happen through the `ingest` edge function.

**Keyless ingestion.** A GitHub Action rebuilds the dataset, embeds it and posts batches to the edge function,
which only accepts a GitHub OIDC token issued for this repository's `main` branch. No database password or
API key is stored in GitHub or in the code.

## MCP server

Five read-only tools, usable from Claude Desktop, Cursor or any MCP client:

| Tool | What it does |
|---|---|
| `search_listings` | Filters + free-text wishes → compact results with signal, discount and caveats |
| `get_listing` | Full details plus a plain-language explanation of the valuation |
| `compare_listings` | 2–6 listings side by side |
| `neighborhood_stats` | Median price, USD/m² quartiles, size, expenses and opportunity counts by area |
| `estimate_price` | Expected price and typical range for a property described by its features |

```json
{
  "mcpServers": {
    "ba-property-radar": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/franciscorzamarripa-svg/ba-property-radar[mcp]", "radar-mcp"]
    }
  }
}
```

It reads the public demo project by default; set `RADAR_DB_URL` to use your own Postgres.

## Agent

`radar ask` answers questions in Spanish (or English) with listings it actually retrieved. It is a small explicit
graph rather than a framework, so each step is typed, testable and traced:

```
question ─▶ plan ─────────────▶ act ──────────────────────▶ answer ─────────────────────▶ reply + trace
            LLM → JSON → Pydantic   calls one radar tool;        LLM writes from tool output
            (1 retry with the       empty search → relax          only; a guardrail removes
            validation error);      filters step by step and      any listing id the tools
            rule-based parser if    say which one                 did not return; template
            the LLM fails                                         answer if the LLM is down
```

```bash
export GEMINI_API_KEY=...   # free, Google AI Studio (optional)
export GROQ_API_KEY=...     # free fallback (optional)
radar ask "oportunidades en Núñez de más de 80 m2 apto crédito"
radar ask "cuánto vale un depto de 50 m2 en Belgrano R con cochera" --json   # full trace
radar ask "compará syn-001175 y syn-000360" --provider offline               # no LLM at all
```

Design choices:

- **Provider-agnostic, free tiers only.** Plain HTTP clients for Gemini and any OpenAI-compatible API (Groq by
  default), chained with fallback. No vendor SDKs.
- **Degrades instead of failing.** Without keys, or when both providers are rate-limited, a deterministic Spanish
  parser builds the plan and a template writes the answer. The same parser is the baseline the LLM planner is
  evaluated against in stage 5.
- **Grounded by construction.** The model only sees tool outputs; citations are checked against the ids the tools
  returned, and opportunity signals are always presented as estimates with their caveats.

## Demo app

`app/streamlit_app.py` (Streamlit Community Cloud): chat with the agent, a filter search with a map, market
statistics by sub-neighborhood and a price estimator. It reads the public Supabase project with its read-only key;
Gemini/Groq keys, if present, come from Streamlit secrets. Run it locally with `streamlit run app/streamlit_app.py`.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q
radar build --source synthetic --n 30000      # -> data/processed/{listings,metrics,report}_synthetic.*
# With access to the private scraper output:
radar build --source zonaprop --raw-dir /path/to/raw --out data/private
radar calibrate --raw-dir /path/to/raw         # refresh the aggregates the generator uses
radar search "luminoso con balcón" --neighborhood Palermo --max-price 250000   # live demo database
```

Integration tests run against a real Postgres with pgvector (a service container in CI, or any database in
`RADAR_TEST_DB_URL`), applying the same migrations that run on Supabase.

## Roadmap

| Stage | What | Status |
|---|---|---|
| 1 | Data contract, synthetic generator, price model, opportunity signal | ✅ |
| 2 | Hybrid search (Postgres + pgvector + Spanish full-text, RRF fusion) on Supabase | ✅ |
| 3 | Tools + MCP server (search, estimate price, neighborhood stats, compare) | ✅ |
| 4 | Agent: question → validated filters → tools → cited answer, with provider fallback | ✅ |
| 5 | Evals in CI (golden questions, faithfulness, latency, cost) + Langfuse tracing | |
| 6 | Streamlit demo with chat and map, daily alerts | |

Runs at USD 0/month: Supabase free tier, local embeddings, Gemini/Groq free tiers, GitHub Actions, Streamlit Community Cloud.
