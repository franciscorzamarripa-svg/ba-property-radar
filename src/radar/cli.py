"""Command line entry point.

    radar build --source synthetic --n 30000 --out data/processed
    radar build --source zonaprop --raw-dir ~/scraper/data/raw/segmentado --out data/private
    radar calibrate --raw-dir ~/scraper/data/raw/segmentado
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from radar import calibrate as cal_mod
from radar.clean import validate
from radar.evaluation import detector_report
from radar.model import score
from radar.sources import synthetic, zonaprop_csv

OUTPUT_COLUMNS = [
    "id", "source", "url", "property_type", "neighborhood", "sub_neighborhood", "address", "lat", "lng",
    "price_usd", "expenses_ars", "covered_m2", "total_m2", "m2", "m2_verified", "rooms", "bedrooms", "bathrooms",
    "parking", "age_years", "orientation", "amenities", "description", "published_on", "price_drop_pct",
    "price_m2", "expected_m2", "expected_price_usd", "discount_model", "z_model", "comps_n", "comps_median_m2",
    "discount_comps", "z_comps", "signal", "opportunity_score", "confidence", "caveats", "special_sale",
    "suspicious", "planted_label",
]


def _raw_dir(arg: str | None) -> str:
    path = arg or os.environ.get("RADAR_PRIVATE_DIR")
    if not path:
        raise SystemExit("--raw-dir (or RADAR_PRIVATE_DIR) is required for the zonaprop source")
    return path


def cmd_build(a: argparse.Namespace) -> None:
    t0 = time.time()
    if a.source == "synthetic":
        listings = synthetic.generate(n=a.n, seed=a.seed)
    else:
        listings = zonaprop_csv.load(_raw_dir(a.raw_dir))
    errors = validate(listings)
    if errors:
        raise SystemExit("contract violations:\n" + "\n".join(errors[:20]))
    scored, model, metrics = score(listings)
    metrics["detector"] = detector_report(scored)
    metrics["source"] = a.source
    metrics["n_listings"] = int(len(scored))
    metrics["seconds"] = round(time.time() - t0, 1)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scored[OUTPUT_COLUMNS].to_parquet(out / f"listings_{a.source}.parquet", index=False)
    model.save(out / f"price_model_{a.source}.pkl")
    (out / f"metrics_{a.source}.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False))
    (out / f"report_{a.source}.md").write_text(render_report(metrics), encoding="utf-8")
    print(render_report(metrics))


def cmd_calibrate(a: argparse.Namespace) -> None:
    cal = cal_mod.calibrate(zonaprop_csv.load(_raw_dir(a.raw_dir)))
    cal_mod.save(cal, a.out)
    print(f"calibration from {cal['n_listings']:,} listings -> {a.out}")


def cmd_index(a: argparse.Namespace) -> None:
    from radar.embeddings import get_embedder
    from radar.index import load_edge, load_postgres, rows_with_embeddings

    listings = synthetic.generate(n=a.n, seed=a.seed) if a.source == "synthetic" else zonaprop_csv.load(_raw_dir(a.raw_dir))
    scored, _, _ = score(listings)
    scored = scored[~scored["suspicious"]]
    rows = rows_with_embeddings(scored, get_embedder(a.embedder))
    t0 = time.time()
    if a.db_url:
        n = load_postgres(rows, a.db_url, truncate=a.truncate)
    elif a.supabase_url:
        n = load_edge(rows, a.supabase_url, prune_source=a.source)
    else:
        raise SystemExit("--db-url or --supabase-url is required")
    print(f"indexed {n:,} listings in {time.time() - t0:.0f} s with {a.embedder}")


def cmd_search(a: argparse.Namespace) -> None:
    from radar.embeddings import get_embedder
    from radar.search import PostgresBackend, RestBackend, SearchFilters, search

    if a.db_url:
        backend = PostgresBackend(a.db_url)
    else:
        from radar.tools import PUBLIC_SUPABASE_KEY, PUBLIC_SUPABASE_URL

        backend = RestBackend(a.supabase_url or os.environ.get("SUPABASE_URL", PUBLIC_SUPABASE_URL),
                              a.key or os.environ.get("SUPABASE_PUBLISHABLE_KEY", PUBLIC_SUPABASE_KEY))
    filters = SearchFilters(
        neighborhoods=a.neighborhood, max_price=a.max_price, min_rooms=a.min_rooms,
        signals=["strong", "possible"] if a.opportunities else None,
    )
    for h in search(backend, a.query, filters, k=a.k, embedder=get_embedder(a.embedder)):
        r = h.listing
        area = r["sub_neighborhood"] or r["neighborhood"]
        print(f"{h.score:.4f} [{r['signal']:>10}] USD {r['price_usd']:>9,.0f} · {r['rooms']} amb · {r['m2']:.0f} m² · {area}")
        print(f"        {r['description'][:110]}")


def cmd_ask(a: argparse.Namespace) -> None:
    import json as _json

    from radar.agent import RadarAgent
    from radar.embeddings import get_embedder
    from radar.llm import get_llm
    from radar.search import PostgresBackend, RestBackend
    from radar.tools import PUBLIC_SUPABASE_KEY, PUBLIC_SUPABASE_URL, Radar

    backend = PostgresBackend(a.db_url) if a.db_url else RestBackend(
        os.environ.get("SUPABASE_URL", PUBLIC_SUPABASE_URL), os.environ.get("SUPABASE_PUBLISHABLE_KEY", PUBLIC_SUPABASE_KEY))
    agent = RadarAgent(Radar(backend, get_embedder(a.embedder)), get_llm(a.provider))
    res = agent.ask(a.question)
    if a.json:
        print(_json.dumps(res.to_dict(), ensure_ascii=False, indent=2, default=str))
        return
    print(res.answer)
    print(f"\n[plan: {res.planner} · answer: {res.answerer} · cited {len(res.citations)}/{len(res.retrieved_ids)} · "
          + " · ".join(f"{s.name} {s.ms} ms" for s in res.steps) + "]")


def cmd_eval(a: argparse.Namespace) -> None:
    from pathlib import Path

    from radar import agent_evals
    from radar.agent import RadarAgent
    from radar.embeddings import get_embedder
    from radar.llm import get_llm
    from radar.search import PostgresBackend, RestBackend
    from radar.tools import PUBLIC_SUPABASE_KEY, PUBLIC_SUPABASE_URL, Radar

    backend = PostgresBackend(a.db_url) if a.db_url else RestBackend(
        os.environ.get("SUPABASE_URL", PUBLIC_SUPABASE_URL), os.environ.get("SUPABASE_PUBLISHABLE_KEY", PUBLIC_SUPABASE_KEY))
    llm = get_llm(a.provider)
    label = a.label or a.provider
    cases = agent_evals.load_golden()
    if a.only:
        cases = [c for c in cases if c["id"] in a.only.split(",")]
    summary, results = agent_evals.run(RadarAgent(Radar(backend, get_embedder(a.embedder)), llm), cases, sleep_s=a.sleep)
    agent_evals.save(summary, results, Path(a.out), label)
    print(agent_evals.report_markdown(summary, results, label))
    gates = {"pass_rate": a.min_pass, "intent_accuracy": a.min_intent, "citation_ok_rate": a.min_citations}
    failed = [f"{k} {summary[k]} < {v}" for k, v in gates.items() if v is not None and summary[k] < v]
    if a.max_invented is not None and summary["invented_ids"] > a.max_invented:
        failed.append(f"invented_ids {summary['invented_ids']} > {a.max_invented}")
    if failed:
        raise SystemExit("eval gate failed: " + "; ".join(failed))


def render_report(m: dict) -> str:
    g, b = m["gbm"], m["baseline_ridge"]
    lines = [
        f"# Price model report ({m['source']})",
        "",
        f"Listings: {m['n_listings']:,} · trained on {m['n_train']:,} · built in {m['seconds']} s",
        "",
        "| Model | R² (log USD/m²) | Median abs. error | Within 10% | Within 20% |",
        "|---|---|---|---|---|",
        f"| Gradient boosting | {g['r2_log']} | {g['median_ape']:.1%} | {g['within_10pct']:.0%} | {g['within_20pct']:.0%} |",
        f"| Ridge baseline | {b['r2_log']} | {b['median_ape']:.1%} | {b['within_10pct']:.0%} | {b['within_20pct']:.0%} |",
        "",
        "Signals: " + ", ".join(f"{k} {v:,}" for k, v in sorted(m["signals"].items(), key=lambda kv: -kv[1])),
    ]
    d = m.get("detector")
    if d:
        lines += [
            "",
            "## Opportunity detector vs. planted ground truth",
            "",
            f"Planted: {d['planted']['underpriced']:,} underpriced, {d['planted']['overpriced']:,} overpriced, "
            f"{d['planted']['special_sale']:,} special sales (traps).",
            "",
            "| Rule | Precision | Recall | Flagged |",
            "|---|---|---|---|",
        ]
        for k in ["strong", "strong_or_possible", "top_k_by_score", "overpriced"]:
            r = d[k]
            lines.append(f"| {k} | {r['precision']:.0%} | {r['recall']:.0%} | {r['flagged']:,} |")
        lines += ["", f"Special sales wrongly reported as opportunities: {d['special_sales_flagged_as_opportunity']}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="radar")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="load listings, fit the price model and score opportunities")
    b.add_argument("--source", choices=["synthetic", "zonaprop"], default="synthetic")
    b.add_argument("--n", type=int, default=30_000, help="synthetic listings to generate")
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--raw-dir")
    b.add_argument("--out", default="data/processed")
    b.set_defaults(func=cmd_build)
    c = sub.add_parser("calibrate", help="recompute data/calibration/calibration.json from private data")
    c.add_argument("--raw-dir")
    c.add_argument("--out", default=str(synthetic.DEFAULT_CALIBRATION))
    c.set_defaults(func=cmd_calibrate)
    i = sub.add_parser("index", help="score, embed and load listings into Postgres / Supabase")
    i.add_argument("--source", choices=["synthetic", "zonaprop"], default="synthetic")
    i.add_argument("--n", type=int, default=30_000)
    i.add_argument("--seed", type=int, default=42)
    i.add_argument("--raw-dir")
    i.add_argument("--embedder", choices=["fastembed", "hashing"], default="fastembed")
    i.add_argument("--db-url", help="direct Postgres connection (local development)")
    i.add_argument("--supabase-url", help="load through the ingest edge function (GitHub Actions OIDC)")
    i.add_argument("--truncate", action="store_true")
    i.set_defaults(func=cmd_index)
    q = sub.add_parser("search", help="hybrid search from the command line")
    q.add_argument("query", nargs="?")
    q.add_argument("--neighborhood", action="append")
    q.add_argument("--max-price", type=float)
    q.add_argument("--min-rooms", type=int)
    q.add_argument("--opportunities", action="store_true", help="only strong/possible signals")
    q.add_argument("-k", type=int, default=5)
    q.add_argument("--embedder", choices=["fastembed", "hashing"], default="fastembed")
    q.add_argument("--db-url")
    q.add_argument("--supabase-url")
    q.add_argument("--key", help="Supabase publishable key (read-only)")
    q.set_defaults(func=cmd_search)
    k = sub.add_parser("ask", help="ask the agent a question in natural language")
    k.add_argument("question")
    k.add_argument("--provider", choices=["auto", "gemini", "groq", "offline"], default="auto",
                   help="auto = Gemini, then Groq, then the offline rule-based planner")
    k.add_argument("--embedder", choices=["fastembed", "hashing"], default="fastembed")
    k.add_argument("--db-url")
    k.add_argument("--json", action="store_true", help="print the full trace")
    k.set_defaults(func=cmd_ask)
    e = sub.add_parser("eval", help="run the agent on the golden questions and score it")
    e.add_argument("--provider", choices=["auto", "gemini", "groq", "offline"], default="offline")
    e.add_argument("--label")
    e.add_argument("--embedder", choices=["fastembed", "hashing"], default="fastembed")
    e.add_argument("--db-url")
    e.add_argument("--only", help="comma-separated case ids")
    e.add_argument("--sleep", type=float, default=0.0, help="seconds between questions (free-tier rate limits)")
    e.add_argument("--out", default="evals/results")
    e.add_argument("--min-pass", type=float)
    e.add_argument("--min-intent", type=float)
    e.add_argument("--min-citations", type=float)
    e.add_argument("--max-invented", type=int)
    e.set_defaults(func=cmd_eval)
    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
