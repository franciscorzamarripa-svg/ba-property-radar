# BA Property Radar

An agentic opportunity radar for the Buenos Aires real-estate market. It estimates what every listing *should*
cost, flags the ones priced well below that, and (in later stages) lets an AI agent answer questions like
*"2-room apartments in Núñez under USD 120k that are 15% below their expected price, and why"* with citations,
through a chat UI and an MCP server.

> **Status: stage 1 of 6 (data + price model).** See the [roadmap](#roadmap).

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

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q
radar build --source synthetic --n 30000      # -> data/processed/{listings,metrics,report}_synthetic.*
# With access to the private scraper output:
radar build --source zonaprop --raw-dir /path/to/raw --out data/private
radar calibrate --raw-dir /path/to/raw         # refresh the aggregates the generator uses
```

## Roadmap

| Stage | What | Status |
|---|---|---|
| 1 | Data contract, synthetic generator, price model, opportunity signal | ✅ |
| 2 | Hybrid search (Postgres + pgvector + Spanish full-text, RRF fusion) on Supabase | ⏳ |
| 3 | Tools + MCP server (search, estimate price, neighborhood stats, compare) | |
| 4 | LangGraph agent with structured filters, citations and fallbacks | |
| 5 | Evals in CI (golden questions, faithfulness, latency, cost) + Langfuse tracing | |
| 6 | Streamlit demo with chat and map, daily alerts | |

Runs at USD 0/month: Supabase, Gemini/Groq free tiers, GitHub Actions, Streamlit Community Cloud.
