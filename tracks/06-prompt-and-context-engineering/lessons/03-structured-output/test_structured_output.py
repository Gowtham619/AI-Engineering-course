import json

import pytest
from pydantic import ValidationError

from aicourse.llm import MockLLM
from structured_output import TicketAnswer, api_schema, ask_with_repair, compare, extract_json, parse_reply

GOOD = '{"category": "billing", "urgency": "low", "order_id": null}'


def test_schema_is_closed_and_complete():
    schema = api_schema()
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"]) == {"category", "urgency", "order_id"}
    assert schema["properties"]["category"]["enum"] == ["billing", "technical", "account", "shipping", "refund"]
    assert "pattern" not in json.dumps(schema) and "title" not in json.dumps(schema)


def test_model_rejects_what_the_program_cannot_use():
    assert TicketAnswer.model_validate_json(GOOD).order_id is None
    assert TicketAnswer.model_validate_json(GOOD.replace("null", '"A1234"')).order_id == "A1234"
    for bad in (GOOD.replace("billing", "Billing"), GOOD.replace("null", '"12345"'),
                GOOD[:-1] + ', "notes": "x"}', '{"category": "billing"}'):
        with pytest.raises(ValidationError):
            TicketAnswer.model_validate_json(bad)


@pytest.mark.parametrize("text", [GOOD, f"Here you go:\n```json\n{GOOD}\n```", f"Answer: {GOOD} Hope that helps!",
                                  'not json {broken} then ' + GOOD])
def test_extract_json_finds_the_object(text):
    assert json.loads(extract_json(text)) == json.loads(GOOD)


def test_extract_json_respects_braces_inside_strings():
    text = 'x {"a": "a } brace", "b": {"c": 1}} y'
    assert json.loads(extract_json(text)) == {"a": "a } brace", "b": {"c": 1}}
    assert extract_json("no json here") is None and extract_json("{not: valid}") is None


def test_parse_reply_reports_usable_errors():
    assert parse_reply(GOOD).value is not None and not parse_reply(GOOD).extracted
    fenced = parse_reply(f"```json\n{GOOD}\n```")
    assert fenced.value is not None and fenced.extracted
    error = parse_reply(GOOD.replace("billing", "Billing")).error
    assert error.startswith("- category:") and "'refund'" in error
    assert parse_reply("Sure! It is billing.").error == "The reply contained no JSON object."


def test_repair_sends_the_error_back_and_stops_when_valid():
    llm = MockLLM(['{"type": "billing"}', GOOD])
    result = ask_with_repair(llm, "system", "ticket")
    assert result.value.category == "billing" and result.attempts == 2 and len(result.errors) == 1
    retry = llm.calls[1]["messages"]
    assert retry[1] == {"role": "assistant", "content": '{"type": "billing"}'}
    assert "not valid JSON" in retry[2]["content"] and "category" in retry[2]["content"]


def test_repair_gives_up_after_the_limit_and_survives_errors():
    result = ask_with_repair(MockLLM(["nope"] * 5), "s", "t", max_attempts=3)
    assert result.value is None and result.attempts == 3 and len(result.errors) == 3
    flaky = ask_with_repair(MockLLM([GOOD], fail_times=1), "s", "t")
    assert flaky.value is not None and flaky.attempts == 2 and flaky.errors[0].startswith("call failed")


def test_comparison_shows_each_layer():
    rows = {label: (usable, correct, calls) for label, usable, correct, calls in compare(80)}
    assert rows["json.loads on the reply"][0] < 0.8 < rows["extract, then validate"][0]
    assert rows["keys not named: extract"][0] == 0 and rows["keys not named: + repair"][0] > 0.9
    assert rows["keys not named: + repair"][2] > 1.9
