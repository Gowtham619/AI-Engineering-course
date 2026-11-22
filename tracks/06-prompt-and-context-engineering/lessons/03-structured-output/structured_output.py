"""Lesson 6.3: getting data a program can use out of a model, every time.

    uv run python tracks/06-prompt-and-context-engineering/lessons/03-structured-output/structured_output.py

Three layers, from weakest to strongest guarantee:
  1. ask for JSON in the prompt, then extract and validate what comes back;
  2. on failure, show the model the error and ask again (repair);
  3. let the API enforce a JSON schema (constrained decoding, lesson 5.6).
Layers 1 and 2 run offline against the simulator. Layer 3 needs a real model.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from aicourse.llm import LLM, LLMError
from aicourse.simllm import lesson_llm
from aicourse.tickets import CATEGORIES, DEFINITIONS, generate_tickets

Category = Literal["billing", "technical", "account", "shipping", "refund"]


class TicketAnswer(BaseModel):
    """The contract between the model and the rest of the program."""

    model_config = ConfigDict(extra="forbid")              # unknown keys are an error, not silently ignored

    category: Category
    urgency: Literal["high", "low"]
    order_id: str | None = Field(pattern=r"^A\d{4}$")      # None when the ticket has no order number


def api_schema(model: type[BaseModel] = TicketAnswer) -> dict:
    """The model's JSON schema in the form structured-output APIs accept: every property required,
    no extra properties. Formats and patterns are checked by our own validation afterwards."""
    schema = model.model_json_schema()
    schema["required"] = list(schema["properties"])
    schema["additionalProperties"] = False
    for prop in schema["properties"].values():
        prop.pop("title", None)
        prop.pop("default", None)
        prop.pop("pattern", None)
        for option in prop.get("anyOf", []):
            option.pop("pattern", None)
    schema.pop("title", None)
    schema.pop("description", None)
    return schema


# --- Layer 1: extract and validate ----------------------------------------------------------------------------------

def extract_json(text: str) -> str | None:
    """The first complete JSON object in `text`, wherever it is: bare, in a code fence, or after a preamble.
    Scans for balanced braces, respecting strings, so braces inside string values do not confuse it."""
    start = text.find("{")
    while start != -1:
        depth, in_string, escaped = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                escaped = not escaped and ch == "\\"
                if ch == '"' and not escaped:
                    in_string = False
                if ch != "\\":
                    escaped = False
            elif ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:i + 1]
                    try:
                        json.loads(candidate)
                        return candidate
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def describe_errors(error: ValidationError) -> str:
    """Validation errors as short sentences a model (or a person) can act on."""
    lines = []
    for e in error.errors():
        where = ".".join(str(p) for p in e["loc"]) or "the object"
        lines.append(f"- {where}: {e['msg']}")
    return "\n".join(lines)


@dataclass
class Parsed:
    value: TicketAnswer | None
    error: str | None = None
    extracted: bool = False                   # True if JSON had to be dug out of surrounding text


def parse_reply(text: str) -> Parsed:
    try:
        return Parsed(TicketAnswer.model_validate_json(text))
    except ValidationError as direct:
        candidate = extract_json(text)
        if candidate is None:
            return Parsed(None, "The reply contained no JSON object.")
        try:
            return Parsed(TicketAnswer.model_validate_json(candidate), extracted=True)
        except ValidationError as inner:
            return Parsed(None, describe_errors(inner), extracted=True)
        finally:
            del direct


# --- Layer 2: repair -----------------------------------------------------------------------------------------------

@dataclass
class Result:
    value: TicketAnswer | None
    attempts: int
    errors: list[str] = field(default_factory=list)


def ask_with_repair(llm: LLM, system: str, user: str, max_attempts: int = 3) -> Result:
    """Ask; if the reply does not validate, send it back with the errors and ask again.
    Each retry is a full extra request: count them, and cap them."""
    messages = [{"role": "user", "content": user}]
    errors: list[str] = []
    for attempt in range(1, max_attempts + 1):
        try:
            text = llm.complete(messages, system=system, max_tokens=300).text
        except LLMError as e:
            errors.append(f"call failed: {e}")
            continue
        parsed = parse_reply(text)
        if parsed.value is not None:
            return Result(parsed.value, attempt, errors)
        errors.append(parsed.error or "invalid")
        messages += [{"role": "assistant", "content": text},
                     {"role": "user", "content": "That reply was not valid JSON for the required schema:\n"
                                                 f"{parsed.error}\nReturn only the corrected JSON object."}]
    return Result(None, max_attempts, errors)


# --- Layer 3: the API enforces the schema ------------------------------------------------------------------------------

def ask_claude_structured(system: str, user: str, model: str = "claude-opus-5-5") -> TicketAnswer:
    """Structured outputs on the Claude API: `output_config.format` constrains decoding to the schema,
    so the reply is guaranteed to parse. Validation still runs, for the rules the schema cannot express.
    Needs `uv sync --extra claude` and credentials; it costs money. Not run by the tests."""
    import anthropic

    client = anthropic.Anthropic()
    response = client.beta.messages.create(
        model=model, max_tokens=1024, system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"format": {"type": "json_schema", "schema": api_schema()}},
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
    )
    if response.stop_reason == "refusal":
        raise LLMError("the model declined the request")
    if response.stop_reason == "max_tokens":
        raise LLMError("the reply was cut off before the JSON was complete")
    text = next(block.text for block in response.content if block.type == "text")
    return TicketAnswer.model_validate_json(text)


# --- The experiment ------------------------------------------------------------------------------------------------------

LOOSE = ("Classify the support ticket into one of: " + ", ".join(CATEGORIES) + ". "
         'Reply in JSON with the keys "category", "urgency" and "order_id".')
DEFINED = ("Definitions:\n" + "\n".join(f"- {k}: {v}" for k, v in DEFINITIONS.items()) + "\n\n"
           "Urgency: high if the customer asks for it to be fixed today, immediately, urgently or asap; otherwise low.\n"
           'If there is no order number, set "order_id" to null.\n\n')


def compare(n: int = 300) -> list[tuple[str, float, float, float]]:
    """(method, share usable, accuracy, mean requests per ticket) for each way of reading the reply."""
    llm = lesson_llm()
    tickets = generate_tickets(n, seed=4)
    rows = []
    unnamed = DEFINED + "Classify the support ticket into one of: " + ", ".join(CATEGORIES) + ". Reply in JSON."
    for label, system, how in (("json.loads on the reply", DEFINED + LOOSE, "strict"),
                               ("extract, then validate", DEFINED + LOOSE, "extract"),
                               ("extract, validate, repair", DEFINED + LOOSE, "repair"),
                               ('prompt says "only JSON"', DEFINED + LOOSE + " Respond with only the JSON object.", "strict"),
                               ("keys not named: extract", unnamed, "extract"),
                               ("keys not named: + repair", unnamed, "repair")):
        usable = correct = calls = 0
        for t in tickets:
            if how == "repair":
                result = ask_with_repair(llm, system, t.text)
                value, calls = result.value, calls + result.attempts
            else:
                text = llm.complete([{"role": "user", "content": t.text}], system=system).text
                calls += 1
                parsed = parse_reply(text)
                value = parsed.value if (how == "extract" or not parsed.extracted) else None
            usable += value is not None
            correct += value is not None and value.category == t.category
        rows.append((label, usable / n, correct / n, calls / n))
    return rows


if __name__ == "__main__":
    print(json.dumps(api_schema(), indent=2))
    print(f"\n{'method':28} {'usable':>7} {'correct':>8} {'requests':>9}")
    for label, usable, correct, calls in compare():
        print(f"{label:28} {usable:>7.0%} {correct:>8.0%} {calls:>9.2f}")

    for bad in ('{"category": "Billing", "urgency": "low", "order_id": null}',
                '{"category": "billing", "urgency": "low", "order_id": "12345", "notes": "x"}',
                "Sure! The category is billing."):
        print(f"\n{bad}\n{parse_reply(bad).error}")
