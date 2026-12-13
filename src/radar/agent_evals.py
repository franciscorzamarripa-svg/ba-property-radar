"""Agent evals: a golden set of questions with the plan each one should produce, scored end to end.

Per question it checks
- planning: intent, each expected filter / id / property field, and constraints the user never asked for;
- grounding: citations exist when expected, every cited id was retrieved, no listing id was invented;
- faithfulness: every USD amount in the answer appears in the tool output (or is a difference/sum of two of them);
- latency and which planner/answerer actually ran (LLM vs. rule-based fallback).

Runs offline in CI on every push (rule-based planner, template answers: a deterministic regression gate) and with the
real LLMs on demand, so the LLM planner is always compared against the same baseline."""

from __future__ import annotations

import json
import re
import statistics
import time
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any

from radar.agent import AgentResult, RadarAgent

GOLDEN = Path(__file__).resolve().parents[2] / "evals" / "golden.jsonl"
HARD_KEYS = {"min_price", "max_price", "min_rooms", "max_rooms", "min_m2", "max_m2", "signals", "required_amenities", "exclude_caveats"}
USD_RE = re.compile(r"(?:USD|US\$|u\$s|\$)\s?(\d[\d.,\s  ]*\d|\d)(\s?(?:k|mil)\b)?", re.I)


@dataclass
class CaseResult:
    id: str
    question: str
    passed: bool
    intent_ok: bool
    fields_ok: int
    fields_total: int
    field_errors: list[str]
    extra_constraints: list[str]
    cited: int
    citation_ok: bool
    invented_ids: list[str]
    unsupported_numbers: list[float]
    planner: str
    answerer: str
    ms: int
    answer: str = ""
    trace: dict[str, Any] = field(default_factory=dict)


def load_golden(path: Path = GOLDEN) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _same(expected: Any, got: Any) -> bool:
    if isinstance(expected, list):
        return isinstance(got, list) and {str(x).lower() for x in expected} == {str(x).lower() for x in got}
    if isinstance(expected, bool) or isinstance(got, bool):
        return bool(expected) == bool(got)
    if isinstance(expected, int | float) and isinstance(got, int | float):
        return abs(expected - got) <= 0.01 * max(abs(expected), 1)
    return expected == got


def score_plan(expect: dict, res: AgentResult) -> tuple[bool, int, int, list[str], list[str]]:
    plan = res.plan.model_dump(exclude_none=True)
    filters = plan.get("filters", {})
    errors, ok, total = [], 0, 0
    for k, v in expect.get("filters", {}).items():
        total += 1
        if _same(v, filters.get(k)):
            ok += 1
        else:
            errors.append(f"filters.{k}: expected {v!r}, got {filters.get(k)!r}")
    for k in ("listing_ids", "market_neighborhood", "market_property_type", "market_rooms", "limit"):
        if k in expect:
            total += 1
            if _same(expect[k], plan.get(k)):
                ok += 1
            else:
                errors.append(f"{k}: expected {expect[k]!r}, got {plan.get(k)!r}")
    for k, v in expect.get("property", {}).items():
        total += 1
        got = (plan.get("property") or {}).get(k)
        if _same(v, got):
            ok += 1
        else:
            errors.append(f"property.{k}: expected {v!r}, got {got!r}")
    if "relaxed" in expect:
        total += 1
        if bool(res.relaxed) == bool(expect["relaxed"]):
            ok += 1
        else:
            errors.append(f"relaxed: expected {expect['relaxed']}, got {res.relaxed}")
    extra = sorted(k for k in HARD_KEYS & set(filters) if k not in expect.get("filters", {}))
    return res.plan.intent == expect["intent"], ok, total, errors, extra


def _numbers(obj: Any) -> list[float]:
    out: list[float] = []
    if isinstance(obj, dict):
        for v in obj.values():
            out += _numbers(v)
    elif isinstance(obj, list):
        for v in obj:
            out += _numbers(v)
    elif isinstance(obj, int | float) and not isinstance(obj, bool):
        out.append(float(obj))
    elif isinstance(obj, str):
        out += [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", obj) if x.replace(",", "").replace(".", "").isdigit()]
    return out


def _parse_usd(raw: str, suffix: str | None) -> float | None:
    s = re.sub(r"[\s  ]", "", raw)
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", s):
        v = float(re.sub(r"[.,]", "", s))
    else:
        try:
            v = float(s.replace(",", "."))
        except ValueError:
            return None
    if suffix and suffix.strip().lower() in ("k", "mil"):
        v *= 1000
    return v


def unsupported_numbers(answer: str, tool_output: Any) -> list[float]:
    """USD amounts in the answer that are not in the tool output, nor a difference/sum of two values there."""
    source = [n for n in _numbers(tool_output) if n >= 100]
    pairs = {round(abs(a - b)) for a, b in combinations(source, 2)} | {round(a + b) for a, b in combinations(source, 2)} if len(source) < 400 else set()
    bad = []
    for m in USD_RE.finditer(answer):
        v = _parse_usd(m.group(1), m.group(2))
        if v is None or v < 100:
            continue
        tol = max(0.015 * v, 1.0)
        if any(abs(v - s) <= tol for s in source) or any(abs(v - p) <= tol for p in pairs):
            continue
        bad.append(v)
    return bad


def run_case(agent: RadarAgent, case: dict) -> CaseResult:
    t0 = time.perf_counter()
    res = agent.ask(case["question"])
    ms = round((time.perf_counter() - t0) * 1000)
    intent_ok, ok, total, errors, extra = score_plan(case["expect"], res)
    tool = next((s.output for s in res.steps if s.name == "tool"), {})
    invented = list(res.dropped_citations)
    citation_ok = set(res.citations) <= set(res.retrieved_ids) and (bool(res.citations) or not case.get("must_cite"))
    bad_numbers = unsupported_numbers(res.answer, tool)
    passed = intent_ok and ok == total and citation_ok and not invented and not bad_numbers
    return CaseResult(case["id"], case["question"], passed, intent_ok, ok, total, errors, extra, len(res.citations),
                      citation_ok, invented, bad_numbers, res.planner, res.answerer, ms, res.answer, res.to_dict())


def summarize(results: list[CaseResult]) -> dict[str, Any]:
    n = len(results)
    lat = sorted(r.ms for r in results)
    fields_total = sum(r.fields_total for r in results)
    return {
        "cases": n,
        "pass_rate": round(sum(r.passed for r in results) / n, 3),
        "intent_accuracy": round(sum(r.intent_ok for r in results) / n, 3),
        "field_accuracy": round(sum(r.fields_ok for r in results) / fields_total, 3) if fields_total else None,
        "cases_with_extra_constraints": sum(bool(r.extra_constraints) for r in results),
        "citation_ok_rate": round(sum(r.citation_ok for r in results) / n, 3),
        "invented_ids": sum(len(r.invented_ids) for r in results),
        "answers_with_unsupported_numbers": sum(bool(r.unsupported_numbers) for r in results),
        "latency_p50_ms": round(statistics.median(lat)),
        "latency_p95_ms": lat[min(n - 1, round(0.95 * (n - 1)))],
        "planner": {p: sum(r.planner == p for r in results) for p in sorted({r.planner for r in results})},
        "answerer": {a: sum(r.answerer == a for r in results) for a in sorted({r.answerer for r in results})},
    }


def run(agent: RadarAgent, cases: list[dict], sleep_s: float = 0.0) -> tuple[dict, list[CaseResult]]:
    results = []
    for i, c in enumerate(cases):
        if i and sleep_s:
            time.sleep(sleep_s)  # free tiers are rate limited (Gemini ~10-15 requests/min)
        results.append(run_case(agent, c))
    return summarize(results), results


def report_markdown(summary: dict, results: list[CaseResult], label: str) -> str:
    lines = [f"## Agent evals: {label}", "", "| metric | value |", "|---|---|"]
    for k, v in summary.items():
        lines.append(f"| {k} | {v} |")
    failed = [r for r in results if not r.passed]
    lines += ["", f"### Failed cases ({len(failed)})" if failed else "All cases passed."]
    for r in failed:
        why = r.field_errors + ([] if r.intent_ok else [f"intent: got {r.trace['plan'].get('intent')}"])
        why += [f"invented ids {r.invented_ids}"] if r.invented_ids else []
        why += [f"unsupported USD amounts {r.unsupported_numbers}"] if r.unsupported_numbers else []
        why += [] if r.citation_ok else ["no valid citations"]
        lines.append(f"- **{r.id}** {r.question}: " + "; ".join(why))
    return "\n".join(lines) + "\n"


def save(summary: dict, results: list[CaseResult], out_dir: Path, label: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"summary_{label}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    with (out_dir / f"cases_{label}.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(asdict(r), ensure_ascii=False, default=str) + "\n")
    (out_dir / f"report_{label}.md").write_text(report_markdown(summary, results, label), encoding="utf-8")
