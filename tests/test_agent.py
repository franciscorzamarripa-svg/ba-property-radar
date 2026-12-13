"""Agent: rule-based planner (no DB), LLM planner/answer with a scripted model, guardrails and fallbacks."""

import json
import os

import httpx
import pytest

from radar.agent import Plan, RadarAgent, enforce_citations, normalize_plan, rule_plan
from radar.llm import FallbackLLM, GeminiLLM, GroqLLM, ProviderError, ScriptedLLM
from radar.search import SearchFilters

DSN = os.environ.get("RADAR_TEST_DB_URL")
needs_db = pytest.mark.skipif(not DSN, reason="set RADAR_TEST_DB_URL to a Postgres with pgvector")


@pytest.mark.parametrize(("question", "expected"), [
    ("Busco depto luminoso con balcón en Palermo Hollywood hasta 200 mil, 3 ambientes",
     {"sub_neighborhoods": ["Palermo Hollywood"], "max_price": 200_000, "min_rooms": 3, "max_rooms": 3,
      "required_amenities": ["balcon"], "property_types": ["Departamento"]}),
    ("oportunidades en Núñez de más de 80 m2 apto crédito",
     {"neighborhoods": ["Núñez"], "min_m2": 80, "signals": ["strong", "possible"], "exclude_caveats": ["no_credit"]}),
    ("casa con jardín y parrilla en Saavedra entre 300k y 450k",
     {"neighborhoods": ["Saavedra"], "property_types": ["Casa"], "min_price": 300_000, "max_price": 450_000}),
    ("PH para reciclar, 2 dormitorios o más, hasta 150.000 usd", {"property_types": ["PH"], "min_rooms": 3, "max_price": 150_000}),
])
def test_rule_planner_extracts_filters(question, expected):
    plan = rule_plan(question)
    assert plan.intent == "search"
    got = plan.filters.model_dump(exclude_none=True)
    for k, v in expected.items():
        assert got[k] == v, (k, got)


@pytest.mark.parametrize(("question", "intent"), [
    ("cuánto vale un depto de 50 m2 en Belgrano R con cochera", "valuation"),
    ("precio promedio del m2 en Palermo para 2 ambientes", "market"),
    ("compará syn-000123 y syn-000456", "compare"),
    ("contame de syn-000123", "details"),
    ("busco alquiler en Palermo", "unsupported"),
])
def test_rule_planner_intents(question, intent):
    assert rule_plan(question).intent == intent


def test_normalize_moves_sub_neighborhoods_and_picks_up_ids():
    plan = Plan(intent="compare", filters=SearchFilters(neighborhoods=["palermo soho", "Nuñez"]))
    out = normalize_plan(plan, "comparar SYN-000001 con syn-000002")
    assert out.filters.neighborhoods == ["Núñez"] and out.filters.sub_neighborhoods == ["Palermo Soho"]
    assert out.listing_ids == ["syn-000001", "syn-000002"]


def test_citation_guardrail_drops_unknown_ids():
    text, cited, dropped = enforce_citations("Mirá [syn-000001] y [syn-999999].", ["syn-000001"])
    assert cited == ["syn-000001"] and dropped == ["syn-999999"]
    assert "syn-999999" not in text and "(aviso no verificado)" in text


def test_fallback_llm_uses_next_provider():
    def failing(request):
        return httpx.Response(503, json={})

    def groq_ok(request):
        assert request.headers["authorization"] == "Bearer test"
        return httpx.Response(200, json={"choices": [{"message": {"content": "{\"intent\": \"search\"}"}}]})

    gem = GeminiLLM(api_key="test", models="m1", client=httpx.Client(transport=httpx.MockTransport(failing)))
    groq = GroqLLM(api_key="test", client=httpx.Client(transport=httpx.MockTransport(groq_ok)))
    llm = FallbackLLM([gem, groq])
    assert json.loads(llm.complete("s", "u", json_mode=True)) == {"intent": "search"}
    assert llm.last_used == "groq" and "HTTP 503" in llm.errors[0]


# ------------------------------------------------------------------ end to end against the test database
@pytest.fixture(scope="module")
def radar_tools(backend):
    from radar.embeddings import HashingEmbedder
    from radar.model import score
    from radar.sources.synthetic import generate
    from radar.tools import Radar

    _, model, _ = score(generate(n=3000, seed=5), folds=3)
    return Radar(backend, HashingEmbedder(), model=model)


@needs_db
def test_offline_agent_answers_with_citations(radar_tools):
    res = RadarAgent(radar_tools).ask("oportunidades en Palermo hasta 300 mil")
    assert res.planner == "rules" and res.answerer == "template"
    assert res.retrieved_ids and set(res.citations) == set(res.retrieved_ids)
    assert "estimaciones" in res.answer


@needs_db
def test_llm_plan_retry_and_grounded_answer(radar_tools):
    def answer(system, user):
        payload = json.loads(user.split("TOOL_RESULTS:\n", 1)[1])
        first = payload["output"]["results"][0]["id"]
        return f"Te recomiendo [{first}]. También [syn-424242], que es buenísimo."

    llm = ScriptedLLM(
        "this is not json",  # first plan attempt fails validation -> retried with the error
        json.dumps({"intent": "search", "query_text": "balcón", "filters": {"neighborhoods": ["Belgrano"], "max_price": 400000}}),
        answer,
    )
    res = RadarAgent(radar_tools, llm).ask("algo con balcón en Belgrano hasta 400 mil")
    assert res.planner == "llm" and res.steps[0].meta["retries"] == 1
    assert res.plan.filters.neighborhoods == ["Belgrano"]
    assert res.citations == [res.retrieved_ids[0]] and res.dropped_citations == ["syn-424242"]
    assert "Your previous JSON was invalid" in llm.calls[1][1]


@needs_db
def test_agent_relaxes_impossible_filters(radar_tools):
    res = RadarAgent(radar_tools).ask("depto con pileta en Palermo Soho hasta 40 mil")
    assert res.relaxed and res.retrieved_ids
    assert res.answer.startswith("No había resultados exactos")


@needs_db
def test_agent_falls_back_to_rules_when_provider_is_down(radar_tools):
    class Down:
        name = "down"

        def complete(self, *a, **k):
            raise ProviderError("down: HTTP 503")

    res = RadarAgent(radar_tools, Down()).ask("cuánto vale un depto de 60 m2 en Núñez")
    assert res.planner == "rules" and res.answerer == "template"
    assert "Precio estimado: USD" in res.answer


def test_llm_plan_with_nulls_in_property_is_repaired():
    from radar.agent import _parse_json

    raw = json.dumps({"intent": "valuation", "property": {"neighborhood": "Saavedra", "property_type": "PH", "covered_m2": 80,
                                                          "uncovered_m2": None, "rooms": None, "parking": None, "amenities": ["terraza"]}})
    plan = Plan.model_validate(_parse_json(raw))
    assert plan.property.rooms == 3 and plan.property.uncovered_m2 == 0 and plan.assumptions
