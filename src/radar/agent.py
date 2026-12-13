"""The radar agent: question -> plan -> tools -> grounded answer with citations.

A small explicit graph instead of a framework, so every step is visible, typed and testable:

    plan      LLM turns the question into a validated `Plan` (intent + SearchFilters). If the LLM is missing,
              returns invalid JSON twice, or is down, a rule-based Spanish parser takes over.
    act       calls the radar tools deterministically. An empty search is retried with relaxed filters,
              and the answer says which filter was relaxed.
    answer    LLM writes the reply from the tool outputs only. A guardrail drops citations of listings the
              tools did not return; with no LLM a template answer is used.

Every step is recorded in `AgentResult.steps` (inputs, outputs, timings) for evals and tracing."""

from __future__ import annotations

import json
import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from radar.llm import LLM, FallbackLLM, ProviderError
from radar.search import SearchFilters
from radar.tools import PropertySpec, Radar

AREAS: dict[str, list[str]] = {
    "Palermo": ["Palermo Hollywood", "Palermo Soho", "Palermo Chico", "Palermo Nuevo", "Palermo Viejo",
                "Las Cañitas", "Botánico", "Barrio Parque"],
    "Belgrano": ["Belgrano R", "Belgrano C", "Belgrano Chico", "Barrio Chino"],
    "Núñez": ["Lomas de Núñez"],
    "Saavedra": [],
}
SUB_TO_AREA = {s: n for n, subs in AREAS.items() for s in subs}
AMENITY_WORDS = {"balcon": "balcon", "terraza": "terraza", "jardin": "jardin", "patio": "jardin", "pileta": "pileta",
                 "piscina": "pileta", "parrilla": "parrilla", "gimnasio": "gimnasio", "gym": "gimnasio", "sum": "sum",
                 "baulera": "baulera", "seguridad": "seguridad", "amoblado": "amoblado", "amueblado": "amoblado"}
CAVEAT_ES = {
    "pre_construction": "en pozo", "financing": "precio con financiación en cuotas", "no_credit": "no apto crédito",
    "stairs": "por escalera", "ground_floor": "planta baja", "professional": "uso profesional", "to_refurbish": "a reciclar",
}
SIGNAL_ES = {"strong": "oportunidad fuerte", "possible": "posible oportunidad", "market": "precio de mercado",
             "overpriced": "sobrevaluado", "special_sale": "venta especial"}
ID_RE = re.compile(r"\b(?:syn|zp)-[0-9a-z]{3,}\b", re.I)


class Plan(BaseModel):
    intent: Literal["search", "details", "compare", "market", "valuation", "unsupported"]
    query_text: str | None = Field(default=None, description="soft features for full-text + semantic ranking")
    filters: SearchFilters = Field(default_factory=SearchFilters)
    listing_ids: list[str] = Field(default_factory=list)
    property: PropertySpec | None = None
    market_neighborhood: str | None = None
    market_property_type: Literal["Departamento", "PH", "Casa"] | None = None
    market_rooms: int | None = Field(default=None, ge=1, le=12)
    limit: int = Field(default=5, ge=1, le=10)
    reason: str | None = Field(default=None, description="why the question is unsupported")
    assumptions: list[str] = Field(default_factory=list, description="values the user did not give and were filled in")


@dataclass
class Step:
    name: str
    input: Any
    output: Any
    ms: int
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentResult:
    question: str
    answer: str
    plan: Plan
    planner: Literal["llm", "rules"]
    answerer: str
    citations: list[str]
    retrieved_ids: list[str]
    relaxed: list[str]
    steps: list[Step]
    dropped_citations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question, "answer": self.answer, "plan": self.plan.model_dump(exclude_none=True),
            "planner": self.planner, "answerer": self.answerer, "citations": self.citations,
            "retrieved_ids": self.retrieved_ids, "relaxed": self.relaxed, "dropped_citations": self.dropped_citations,
            "steps": [{"name": s.name, "ms": s.ms, **s.meta} for s in self.steps],
        }


# --------------------------------------------------------------------------------------------- prompts
PLAN_SYSTEM = f"""You turn questions about residential properties for sale in Buenos Aires into a JSON plan for a search tool.
Covered area (neighborhood -> sub-neighborhoods): {json.dumps(AREAS, ensure_ascii=False)}.
Prices are in USD. "ambientes" (rooms) counts living room + bedrooms: "2 dormitorios" = 3 ambientes, "monoambiente" = 1.

Return ONLY a JSON object with these keys (omit the ones you do not need):
- intent: "search" (find listings) | "details" (one listing id) | "compare" (2-6 listing ids) |
  "market" (prices/averages of an area) | "valuation" (how much is a property worth) | "unsupported" (anything else:
  rentals, other cities, legal or financial advice, chit-chat)
- query_text: short Spanish keywords for soft preferences that are NOT hard filters (e.g. "luminoso, silencioso, reciclado").
  Never put prices, rooms or neighborhood names here.
- filters: {{neighborhoods, sub_neighborhoods, property_types ["Departamento","PH","Casa"], min_price, max_price,
  min_rooms, max_rooms, min_m2, max_m2, required_amenities [balcon, terraza, jardin, pileta, parrilla, gimnasio, sum,
  baulera, seguridad, amoblado], signals ["strong","possible","market","overpriced"], min_discount (0.15 = 15% below
  expected), exclude_caveats [pre_construction, no_credit, stairs, ground_floor, professional, financing, to_refurbish]}}
- listing_ids: ids mentioned in the question (they look like syn-001234)
- property: for valuation {{neighborhood, sub_neighborhood, property_type, covered_m2, uncovered_m2, rooms, parking, age_years, amenities}}
- market_neighborhood, market_property_type, market_rooms: for market questions
- limit: how many listings to show (default 5, max 10)
- reason: for unsupported

Rules: "oportunidad", "ganga", "barato para lo que es", "debajo del precio" -> signals ["strong","possible"].
"apto crédito" -> exclude_caveats ["no_credit"]. "con ascensor" -> exclude_caveats ["stairs"]. "a estrenar" or
"en pozo" are preferences: put them in query_text. A sub-neighborhood goes in sub_neighborhoods, not neighborhoods.
"hasta 200 mil" -> max_price 200000. Only use values the user said; never invent constraints."""

ANSWER_SYSTEM = """You are a real-estate research assistant for Buenos Aires. Answer in the user's language (usually
Spanish, Rioplatense tone, "vos"), in at most ~180 words.
Use ONLY the facts in TOOL_RESULTS. Write signals in plain Spanish (strong = "oportunidad fuerte", possible = "posible
oportunidad", market = "precio de mercado", overpriced = "sobrevaluado"), never the raw English codes. Never invent listings, prices, addresses or numbers.
Cite every listing you mention with its id in square brackets, e.g. [syn-001234]. Square brackets are only for listing
ids: never write [est. price] or similar. Do not cite ids that are not in TOOL_RESULTS.
"Opportunity" signals come from a price model plus comparables: present them as estimates, not facts, and mention the
caveats that may explain a low price (no mortgage, walk-up, needs work, etc.).
If filters were relaxed, say so first. If there are assumptions, mention them briefly. If there are no results, say what the user could relax.
The listings are synthetic demo data calibrated on real market aggregates; do not claim they are real offers.
Do not give legal, tax or investment advice: when comparing, lay out the trade-offs (price per m², size, discount,
caveats) and let the user decide; never talk about capital gains or returns. Do not greet; go straight to the answer."""


# --------------------------------------------------------------------------------------------- agent
class RadarAgent:
    def __init__(self, radar: Radar, llm: LLM | None = None):
        self.radar = radar
        self.llm = llm

    def ask(self, question: str) -> AgentResult:
        steps: list[Step] = []
        plan, planner = self._plan(question, steps)
        tool_output, retrieved, relaxed = self._act(plan, steps)
        answer, answerer, citations, dropped = self._answer(question, plan, tool_output, retrieved, relaxed, steps)
        return AgentResult(question, answer, plan, planner, answerer, citations, retrieved, relaxed, steps, dropped)

    # ---------------------------------------------------------------- plan
    def _plan(self, question: str, steps: list[Step]) -> tuple[Plan, Literal["llm", "rules"]]:
        if self.llm is not None:
            t0 = time.perf_counter()
            user, errors = f"Question: {question}", []
            for _ in range(2):  # one retry, showing the model its validation error
                try:
                    raw = self.llm.complete(PLAN_SYSTEM, user, json_mode=True)
                    plan = normalize_plan(Plan.model_validate(_parse_json(raw)), question)
                    steps.append(Step("plan", question, plan.model_dump(exclude_none=True), _ms(t0),
                                      {"planner": "llm", "provider": _provider(self.llm), "retries": len(errors)}))
                    return plan, "llm"
                except (ValidationError, ValueError) as exc:
                    errors.append(str(exc)[:500])
                    user = f"Question: {question}\nYour previous JSON was invalid: {errors[-1]}\nReturn a corrected JSON object."
                except ProviderError as exc:
                    errors.append(str(exc)[:300])
                    break
            steps.append(Step("plan_failed", question, errors, _ms(t0), {"provider": _provider(self.llm), "errors": errors}))
        t0 = time.perf_counter()
        plan = rule_plan(question)
        steps.append(Step("plan", question, plan.model_dump(exclude_none=True), _ms(t0), {"planner": "rules"}))
        return plan, "rules"

    # ---------------------------------------------------------------- act
    def _act(self, plan: Plan, steps: list[Step]) -> tuple[dict[str, Any], list[str], list[str]]:
        t0 = time.perf_counter()
        relaxed: list[str] = []
        if plan.intent == "search":
            filters = plan.filters
            out = self.radar.search_listings(plan.query_text, filters, limit=plan.limit, explain=True)
            for label, relax in RELAXATIONS:
                if out["count"]:
                    break
                new = relax(filters)
                if new is None:
                    continue
                filters = new
                relaxed.append(label)
                out = self.radar.search_listings(plan.query_text, filters, limit=plan.limit, explain=True)
            ids = [r["id"] for r in out["results"]]
            name, args = "search_listings", {"query": plan.query_text, "filters": filters.model_dump(exclude_none=True)}
        elif plan.intent == "details" and plan.listing_ids:
            out = self.radar.get_listing(plan.listing_ids[0])
            ids = [] if "error" in out else [out["id"]]
            name, args = "get_listing", {"listing_id": plan.listing_ids[0]}
        elif plan.intent == "compare" and plan.listing_ids:
            out = self.radar.compare_listings(plan.listing_ids)
            ids = [r["id"] for r in out["listings"]]
            name, args = "compare_listings", {"listing_ids": plan.listing_ids}
        elif plan.intent == "market":
            args = {"neighborhood": plan.market_neighborhood, "property_type": plan.market_property_type, "rooms": plan.market_rooms}
            out, ids, name = self.radar.neighborhood_stats(**args), [], "neighborhood_stats"
        elif plan.intent == "valuation" and plan.property is not None:
            out, ids, name = self.radar.estimate_price(plan.property), [], "estimate_price"
            args = plan.property.model_dump(exclude_none=True)
        else:
            reason = plan.reason or "The radar only covers listings for sale in Palermo, Belgrano, Núñez and Saavedra."
            if plan.intent in ("details", "compare"):
                reason = "Tell me the listing id(s), e.g. syn-001234."
            elif plan.intent == "valuation":
                reason = "To estimate a price I need at least the neighborhood, covered m² and rooms."
            out, ids, name, args = {"unsupported": reason}, [], "none", {}
        steps.append(Step("tool", {"name": name, "args": args}, out, _ms(t0), {"tool": name, "results": len(ids), "relaxed": relaxed}))
        return {"tool": name, "args": args, "output": out}, ids, relaxed

    # ---------------------------------------------------------------- answer
    def _answer(self, question, plan, tool_output, retrieved, relaxed, steps):
        t0 = time.perf_counter()
        if self.llm is not None and plan.intent != "unsupported":
            payload = json.dumps({"relaxed_filters": relaxed, "assumptions": plan.assumptions, **tool_output},
                                 ensure_ascii=False, default=str)
            try:
                text = self.llm.complete(ANSWER_SYSTEM, f"QUESTION: {question}\n\nTOOL_RESULTS:\n{payload}").strip()
                text = re.sub(r"[\u2010\u2011\u2012\u2013\u2212]", "-", text)  # some models write ids with non-ASCII hyphens
                if text:
                    text, cited, dropped = enforce_citations(text, retrieved)
                    if retrieved and not cited:  # model forgot to cite: append the sources so every claim is traceable
                        text += "\n\nAvisos: " + " ".join(f"[{i}]" for i in retrieved)
                        cited = list(retrieved)
                    steps.append(Step("answer", None, text, _ms(t0), {"answerer": _provider(self.llm), "dropped": dropped}))
                    return text, _provider(self.llm), cited, dropped
            except ProviderError as exc:
                steps.append(Step("answer_failed", None, str(exc)[:300], _ms(t0)))
        text = template_answer(plan, tool_output, relaxed)
        cited = [i for i in dict.fromkeys(ID_RE.findall(text)) if i in retrieved]
        steps.append(Step("answer", None, text, _ms(t0), {"answerer": "template"}))
        return text, "template", cited, []


# --------------------------------------------------------------------------------------------- relaxation
def _relax_price(f: SearchFilters) -> SearchFilters | None:
    if f.max_price is None and not f.required_amenities and f.max_rooms is None:
        return None
    return f.model_copy(update={"max_price": f.max_price * 1.15 if f.max_price else None, "required_amenities": None, "max_rooms": None})


def _relax_area(f: SearchFilters) -> SearchFilters | None:
    if not f.sub_neighborhoods:
        return None
    areas = sorted({SUB_TO_AREA[s] for s in f.sub_neighborhoods if s in SUB_TO_AREA} | set(f.neighborhoods or []))
    return f.model_copy(update={"sub_neighborhoods": None, "neighborhoods": areas or None})


def _relax_signals(f: SearchFilters) -> SearchFilters | None:
    if not f.signals or "market" in f.signals or "overpriced" in f.signals:
        return None
    return f.model_copy(update={"signals": None, "min_discount": None})


RELAXATIONS = [
    ("precio máximo +15%, sin exigir amenities ni tope de ambientes", _relax_price),
    ("todo el barrio en vez del sub-barrio", _relax_area),
    ("cualquier precio relativo (no solo oportunidades)", _relax_signals),
]


# --------------------------------------------------------------------------------------------- helpers
def normalize_plan(plan: Plan, question: str) -> Plan:
    """Fix what models commonly get wrong: sub-neighborhoods as neighborhoods, accents, ids not copied."""
    f = plan.filters
    neighborhoods, subs = [], list(f.sub_neighborhoods or [])
    for n in f.neighborhoods or []:
        canon = _canon_area(n)
        if canon in AREAS:
            neighborhoods.append(canon)
        elif canon in SUB_TO_AREA:
            subs.append(canon)
    subs = [c for c in (_canon_area(s) for s in subs) if c in SUB_TO_AREA]
    if f.min_price and f.max_price and f.min_price > f.max_price:
        f = f.model_copy(update={"min_price": f.max_price, "max_price": f.min_price})
    f = f.model_copy(update={"neighborhoods": list(dict.fromkeys(neighborhoods)) or None, "sub_neighborhoods": list(dict.fromkeys(subs)) or None})
    ids = list(dict.fromkeys([i.lower() for i in plan.listing_ids] + [i.lower() for i in ID_RE.findall(question)]))
    market = _canon_area(plan.market_neighborhood) if plan.market_neighborhood else None
    return plan.model_copy(update={"filters": f, "listing_ids": ids, "market_neighborhood": market})


def enforce_citations(text: str, allowed: list[str]) -> tuple[str, list[str], list[str]]:
    """Keep citations of retrieved listings; remove any other id the model wrote (bracketed or not)."""
    allowed_set = {a.lower() for a in allowed}
    cited, dropped = [], []

    def fix(m: re.Match) -> str:
        i = m.group(0).lower()
        if i in allowed_set:
            cited.append(i)
            return m.group(0)
        dropped.append(i)
        return "(aviso no verificado)"

    text = ID_RE.sub(fix, text)
    text = text.replace("[(aviso no verificado)]", "(aviso no verificado)")
    return text, list(dict.fromkeys(cited)), list(dict.fromkeys(dropped))


def template_answer(plan: Plan, tool_output: dict[str, Any], relaxed: list[str]) -> str:
    out, lines = tool_output["output"], []
    if relaxed:
        lines.append("No había resultados exactos, así que relajé: " + "; ".join(relaxed) + ".")
    if "unsupported" in out:
        return out["unsupported"]
    if "error" in out:
        return f"No pude completar la consulta: {out['error']}."
    tool = tool_output["tool"]
    if tool == "search_listings":
        if not out["count"]:
            return " ".join(lines + ["No encontré avisos con esos filtros. Probá subir el precio máximo o sumar barrios."])
        lines.append(f"Encontré {out['count']} aviso{'s' if out['count'] != 1 else ''}:")
        for r in out["results"]:
            disc = r.get("discount_vs_expected")
            extra = f", {abs(disc):.0%} {'debajo' if disc < 0 else 'arriba'} del precio esperado" if disc is not None else ""
            cav = f" Ojo: {', '.join(_caveat_es(c) for c in r['caveats'])}." if r.get("caveats") else ""
            lines.append(f"- [{r['id']}] {r['summary']}: USD {r['price_usd']:,.0f} ({SIGNAL_ES.get(r['signal'], r['signal'])}{extra}).{cav}")
        lines.append("\nLas señales de oportunidad son estimaciones del modelo, no una tasación.")
    elif tool == "get_listing":
        lines.append(f"[{out['id']}] {out['summary']}, USD {out['price_usd']:,.0f}. {out['explanation']}")
    elif tool == "compare_listings":
        for r in out["listings"]:
            lines.append(f"- [{r['id']}] {r['summary']}: USD {r['price_usd']:,.0f}, USD {r['price_m2_usd']:,}/m², {SIGNAL_ES.get(r['signal'], r['signal'])}.")
        if out["listings"]:
            lines.append(f"Más barato por m²: [{out['cheapest_per_m2']}]. Mejor oportunidad según el modelo: [{out['best_opportunity']}].")
        if out["missing"]:
            lines.append("No encontré: " + ", ".join(out["missing"]) + ".")
    elif tool == "neighborhood_stats":
        for a in out["areas"][:8]:
            lines.append(f"- {a.get('area') or a.get('sub_neighborhood') or a.get('neighborhood')}: mediana USD "
                         f"{float(a['median_price_m2']):,.0f}/m² ({a['listings']} avisos).")
    elif tool == "estimate_price":
        lo, hi = out["typical_range_usd"]
        lines.append(f"Precio estimado: USD {out['expected_price_usd']:,.0f} (rango típico USD {lo:,.0f} a {hi:,.0f}).")
        if plan.assumptions:
            lines.append("Supuse: " + "; ".join(plan.assumptions) + ".")
    return "\n".join(lines)


def _caveat_es(text: str) -> str:
    from radar.tools import CAVEAT_TEXT

    key = next((k for k, v in CAVEAT_TEXT.items() if v == text), text)
    return CAVEAT_ES.get(key, text)


def rule_plan(question: str) -> Plan:
    """Deterministic Spanish parser: the offline fallback and the baseline the LLM planner is evaluated against."""
    q = _fold(question)
    ids = [i.lower() for i in ID_RE.findall(question)]
    used: list[str] = []

    def take(pattern: str) -> re.Match | None:
        m = re.search(pattern, q)
        if m:
            used.append(m.group(0))
        return m

    subs = [s for s in sorted(SUB_TO_AREA, key=len, reverse=True) if re.search(rf"\b{_fold(s)}\b", q)]
    for s in subs:
        used.append(_fold(s))
    q_wo_subs = q
    for s in subs:
        q_wo_subs = q_wo_subs.replace(_fold(s), " ")
    areas = [n for n in AREAS if re.search(rf"\b{_fold(n)}\b", q_wo_subs)]
    used += [_fold(n) for n in areas]

    types = []
    for pat, t in ((r"\b(depto|deptos|departamentos?|monoambientes?)\b", "Departamento"), (r"\bph\b", "PH"), (r"\bcasas?\b", "Casa")):
        if take(pat):
            types.append(t)

    num = r"(\d+(?:[.,]\d+)?)\s*(k|mil|millon(?:es)?|m\b)?"
    cur = r"(?:usd|u\$s|us\$|dolares)?"
    not_size = r"(?![\d.,]*\s*(?:m2|metros|amb|dorm))"
    min_price = max_price = None
    if m := take(rf"entre\s*(?:usd|u\$s|us\$)?\s*{num}\s*y\s*(?:usd|u\$s|us\$)?\s*{num}"):
        a, b = _money(m.group(1), m.group(2) or m.group(4)), _money(m.group(3), m.group(4))
        min_price, max_price = min(a, b), max(a, b)
    else:
        if m := take(rf"(?:hasta|menos de|maximo|max|tope|no mas de|por debajo de)\s*{cur}\s*{num}{not_size}"):
            max_price = _money(m.group(1), m.group(2))
        if m := take(rf"(?:desde|mas de|minimo|arriba de)\s*{cur}\s*{num}{not_size}"):
            min_price = _money(m.group(1), m.group(2))
    for v in (min_price, max_price):  # "más de 80 m2" must not become a price
        if v is not None and v < 5000:
            min_price = None if v == min_price else min_price
            max_price = None if v == max_price else max_price

    min_rooms = max_rooms = None
    if take(r"\bmonoambientes?\b"):
        min_rooms = max_rooms = 1
    elif m := take(r"(\d+)\s*(?:o mas|\+)?\s*(amb|ambientes?|dorm|dormitorios?|habitaciones?|cuartos?)\b(\s*o mas)?"):
        n = int(m.group(1)) + (1 if m.group(2).startswith(("dorm", "hab", "cuart")) else 0)
        at_least = "o mas" in m.group(0) or "+" in m.group(0) or bool(re.search(r"(al menos|minimo|por lo menos)\s*$", q[: m.start()]))
        min_rooms, max_rooms = n, None if at_least else n

    min_m2 = max_m2 = None
    if m := take(r"(?:mas de|al menos|minimo|desde)\s*(\d+)\s*(?:m2|m²|metros)"):
        min_m2 = float(m.group(1))
    if m := take(r"(?:hasta|menos de|maximo)\s*(\d+)\s*(?:m2|m²|metros)"):
        max_m2 = float(m.group(1))

    amenities = sorted({v for k, v in AMENITY_WORDS.items() if re.search(rf"\b{k}(es|s)?\b", q)})
    signals = None
    if take(r"oportunidad(es)?|ganga|debajo del precio|subvaluad\w*|bajo precio|barat\w+ para lo que|chollo"):
        signals = ["strong", "possible"]
    elif take(r"sobrevaluad\w*|caros?\b|por encima del (precio|mercado)"):
        signals = ["overpriced"]
    exclude = []
    if take(r"apto credito|con credito|hipotecari\w+"):
        exclude.append("no_credit")
    if take(r"con ascensor|sin escaleras?"):
        exclude.append("stairs")
    limit = 5
    m = take(r"(?:top|mostrame|dame|los|las)\s*(\d{1,2})\s*(?:mejores|avisos|opciones|deptos|propiedades)?")
    if m and 1 <= int(m.group(1)) <= 10 and not re.match(r"\s*(amb|dorm|m2)", q[m.end():]):
        limit = int(m.group(1))

    filters = SearchFilters(
        neighborhoods=areas or None, sub_neighborhoods=subs or None, property_types=types or None,
        min_price=min_price, max_price=max_price, min_rooms=min_rooms, max_rooms=max_rooms, min_m2=min_m2, max_m2=max_m2,
        required_amenities=amenities or None, signals=signals, exclude_caveats=exclude or None,
    )

    if re.search(r"\b(alquiler|alquilar|alquilo|rentar)\b", q) or re.search(r"\b(cordoba|rosario|mendoza|la plata|caballito|recoleta|tigre)\b", q):
        return Plan(intent="unsupported", reason="El radar solo cubre ventas en Palermo, Belgrano, Núñez y Saavedra.")
    if len(ids) >= 2 or (ids and re.search(r"compar", q)):
        return Plan(intent="compare", listing_ids=ids)
    if ids:
        return Plan(intent="details", listing_ids=ids)
    m2 = re.search(r"(\d+)\s*(?:m2|m²|metros)", q)
    if re.search(r"cuanto (vale|valdria|cuesta|sale)|tasa(r|cion|me|lo|la)|valua(r|cion)|precio (estimado|justo)", q) and m2:
        area = (subs and SUB_TO_AREA[subs[0]]) or (areas and areas[0]) or "Palermo"
        return Plan(intent="valuation", property=PropertySpec(
            neighborhood=area, sub_neighborhood=subs[0] if subs else None, property_type=types[0] if types else "Departamento",
            covered_m2=float(m2.group(1)), rooms=min_rooms or max(1, round(float(m2.group(1)) / 30)),
            parking=bool(re.search(r"cochera|garage", q)), amenities=amenities),
            assumptions=[] if min_rooms else [f"{max(1, round(float(m2.group(1)) / 30))} ambientes (estimado por la superficie)"])
    if re.search(r"precio (promedio|medio|del m2|por m2)|cuanto (esta|sale) el m2|valor del m2|mercado|mediana", q):
        return Plan(intent="market", market_neighborhood=(areas or [SUB_TO_AREA[s] for s in subs] or [None])[0],
                    market_property_type=types[0] if types else None, market_rooms=min_rooms)

    soft = q
    for u in sorted(used, key=len, reverse=True):
        soft = soft.replace(u, " ")
    soft = re.sub(r"\d+([.,]\d+)?|usd|u\$s|dolares|\bmil\b|\bk\b", " ", soft)
    words = [w for w in re.findall(r"[a-zñ]+", soft) if w not in _STOP and len(w) > 2]
    return Plan(intent="search", query_text=" ".join(words) or None, filters=filters, limit=limit)


_STOP = frozenset("""busco buscame quiero necesito estoy buscando mostrame dame hay algun alguna algunos algunas encontra encontrame
un una unos unas el la los las de del en con sin para por que y o a al mi me se su sus muy mas menos tipo zona barrio
barrios cerca entre hasta desde donde cual cuales como algo depto deptos departamento departamentos ph casa casas
propiedad propiedades inmueble inmuebles venta comprar compra opciones avisos aviso ambiente ambientes amb dormitorio
dormitorios lindo linda bueno buena tenga tengan tiene tienen sea esten este esta estos estas ese esa precio presupuesto
usd plata mejor mejores top hola favor porfa porfavor gracias barato barata baratos economico economica""".split())  # noqa: SIM905


def _fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s.replace("m²", "m2"))


def _canon_area(name: str) -> str:
    key = _fold(name).strip()
    for n in [*AREAS, *SUB_TO_AREA]:
        if _fold(n) == key:
            return n
    return name


def _money(value: str, unit: str | None) -> float:
    v = float(value.replace(".", "").replace(",", ".")) if re.fullmatch(r"\d{1,3}(\.\d{3})+", value) else float(value.replace(",", "."))
    unit = (unit or "").strip()
    if unit in ("k", "mil"):
        return v * 1_000
    if unit.startswith("millon") or unit == "m":
        return v * 1_000_000
    return v * 1_000 if v < 5000 and unit == "" and v >= 30 else v  # "hasta 250" in this market means USD 250k


def _parse_json(raw: str) -> dict:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            raise ValueError(f"not JSON: {raw[:200]}") from None
        data = json.loads(m.group(0))
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    data.setdefault("intent", "search")
    if data.get("filters") is None:
        data["filters"] = {}
    prop = data.get("property")
    if isinstance(prop, dict):  # models write null for what the user did not say; fill sensible defaults instead
        prop = {k: v for k, v in prop.items() if v is not None}
        assumptions = list(data.get("assumptions") or [])
        if "rooms" not in prop and isinstance(prop.get("covered_m2"), int | float):
            prop["rooms"] = max(1, round(prop["covered_m2"] / 30))
            assumptions.append(f"{prop['rooms']} ambientes (estimado por la superficie)")
        if "neighborhood" not in prop and prop.get("sub_neighborhood") in SUB_TO_AREA:
            prop["neighborhood"] = SUB_TO_AREA[prop["sub_neighborhood"]]
        data["property"], data["assumptions"] = prop, assumptions
    return data


def _provider(llm: LLM) -> str:
    return (llm.last_used or llm.name) if isinstance(llm, FallbackLLM) else llm.name


def _ms(t0: float) -> int:
    return round((time.perf_counter() - t0) * 1000)
