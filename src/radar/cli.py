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
    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
