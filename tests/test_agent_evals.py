"""Eval harness: scoring helpers, and the offline agent as a regression gate on the golden set."""

import os

import pytest

from radar.agent_evals import _parse_usd, load_golden, unsupported_numbers


def test_golden_set_is_well_formed():
    cases = load_golden()
    assert len(cases) >= 30 and len({c["id"] for c in cases}) == len(cases)
    intents = {c["expect"]["intent"] for c in cases}
    assert intents == {"search", "details", "compare", "market", "valuation", "unsupported"}


@pytest.mark.parametrize(("raw", "suffix", "value"), [("115.000", None, 115000), ("115 000", None, 115000), ("2,805", None, 2805),
                                                      ("250", " mil", 250000), ("1.250.000", None, 1250000)])
def test_parse_usd(raw, suffix, value):
    assert _parse_usd(raw, suffix) == value


def test_unsupported_numbers_flags_only_invented_amounts():
    tool = {"results": [{"price_usd": 115000, "expected_price_usd": 160100}, {"price_usd": 199000}]}
    answer = "Cuesta USD 115.000 (esperado USD 160.100), USD 84.000 menos que el otro. Otro a USD 99.000."
    assert unsupported_numbers(answer, tool) == [99000]


@pytest.mark.skipif(not os.environ.get("RADAR_TEST_DB_URL"), reason="needs RADAR_TEST_DB_URL")
def test_offline_agent_meets_the_gate(backend):
    from radar import agent_evals
    from radar.agent import RadarAgent
    from radar.embeddings import HashingEmbedder
    from radar.tools import Radar

    summary, _ = agent_evals.run(RadarAgent(Radar(backend, HashingEmbedder())), load_golden())
    assert summary["pass_rate"] >= 0.85 and summary["invented_ids"] == 0 and summary["citation_ok_rate"] == 1.0
