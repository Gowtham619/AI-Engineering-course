# 6.3 Structured output

**Time:** about 3 hours. **Prerequisites:** 1.5 (Pydantic), 5.6, 6.2. **Needs:** nothing beyond the base install; a real model for the last section.

**After this lesson you can:**

- Define the contract between a model and your program as a Pydantic model
- Extract and validate JSON from a model's reply, robustly
- Repair invalid output by showing the model its errors
- Use an API's structured-output feature, and know what it does and does not guarantee

## Why it matters

Most model calls in production do not produce text for a person. They produce data for a program: a category, a list of fields, a decision, arguments for a function. A reply that is 99% right is useless if the 1% is a missing brace, an unexpected key or `"Billing"` where the code expected `"billing"`. And it fails at the worst place: deep in the pipeline, at 3 a.m., on input nobody tested.

The fix is to treat the model's output like any other untrusted input: define exactly what is acceptable, check every reply against it, and decide in advance what happens when a check fails.

## Concept

### Three layers of guarantee

| Layer | How | Guarantee |
|---|---|---|
| **Ask** | Describe the format in the prompt (lesson 6.2) | None. Usually right, sometimes not |
| **Validate and repair** | Parse, validate against a schema, send errors back and retry | Every *accepted* reply is valid; some requests cost extra calls |
| **Constrain** | The API restricts decoding to a JSON schema (lesson 5.6) | Every reply parses and matches the schema's structure |

Use all three. Constrain where the API allows it, describe the format anyway (the model writes better values when it knows what they are for), and validate everything, because a schema cannot express every rule.

### The contract

Write the expected output as a Pydantic model:

```python
class TicketAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")              # unknown keys are an error
    category: Literal["billing", "technical", "account", "shipping", "refund"]
    urgency: Literal["high", "low"]
    order_id: str | None = Field(pattern=r"^A\d{4}$")      # None when there is none
```

Each line is a decision:

- **`Literal`** for fixed labels, so `"Billing"` or `"payments"` are rejected instead of flowing downstream.
- **`extra="forbid"`**, so a reply with extra keys is noticed rather than half-used.
- **`str | None`** for optional facts. Making the field nullable, and saying so in the prompt, is what lets the model say "not present" instead of inventing a value (lesson 6.2).
- **Patterns and ranges** for values with a known shape.

The same model generates the JSON schema you send to an API, so the contract is written once.

### Extract, then validate

Even when asked for JSON, models sometimes add a preamble or a code fence. Extracting the first complete JSON object is reasonable. Searching for balanced braces must respect strings, or a `}` inside a value breaks it. Extraction recovers the *format*. It must never guess the *content*: if the JSON inside is wrong, it is wrong.

### Repair

When validation fails, send the reply back with the specific errors and ask for a corrected version:

```
That reply was not valid JSON for the required schema:
- category: Input should be 'billing', 'technical', 'account', 'shipping' or 'refund'
Return only the corrected JSON object.
```

Specific errors matter: "invalid" teaches nothing; "category must be one of ..." is easy to fix. Repair costs a full extra request per failure, so cap the attempts and count them. If an item still fails, send it to a fallback: a person, a default, or an error the caller handles.

### Constrained decoding

Several APIs can enforce a JSON schema during generation, using lesson 5.6's technique: tokens that would break the schema are made impossible. On the Claude API this is `output_config.format` with a JSON schema; for tool arguments it is `strict: true` on the tool definition (lesson 6.4).

It guarantees structure: the reply parses, has the required keys and only those, and labels come from the enum. It does not guarantee:

- **Correctness.** A valid `"category": "billing"` can still be the wrong category.
- **Every rule.** APIs support a subset of JSON Schema; patterns, cross-field rules ("a refund needs an order number") and business logic still need your validation.
- **Completion.** A reply cut off by `max_tokens`, or a refusal, is not valid JSON. Check the stop reason.

## Build it from scratch

[structured_output.py](structured_output.py):

```bash
uv run python tracks/06-prompt-and-context-engineering/lessons/03-structured-output/structured_output.py
```

### What each layer recovers

300 tickets, classified with a prompt that asks for JSON and names the keys but does not say "only JSON". The model is the course simulator; **the numbers follow from its documented rules** (rules 9 and 10 in `src/aicourse/simllm.py`), and show what each layer is for. "Usable" means the program received a valid `TicketAnswer`.

```
method                        usable  correct  requests
json.loads on the reply          51%      49%      1.00
extract, then validate          100%      94%      1.00
extract, validate, repair       100%      94%      1.00
prompt says "only JSON"         100%      93%      1.00
keys not named: extract           0%       0%      1.00
keys not named: + repair         99%      96%      2.08
```

- **`json.loads` alone** fails on half the replies: the JSON is there, wrapped in a sentence and a code fence.
- **Extraction** recovers all of them at no extra cost. With these replies, repair has nothing left to fix.
- **Saying "only JSON"** in the prompt fixes the same problem at the source.
- **When the prompt does not name the keys**, the model picks its own (`type`, `priority`, `order`). Every reply is well-formed JSON and none is usable; extraction cannot help, because the problem is the content. **Repair** fixes 99% of them, at the price of 2.08 requests per ticket: more than double the cost.

The lesson of the last two rows: repair is a safety net, not a design. A failure rate that repair has to cover every time is a prompt bug. Fix the prompt, keep the net.

### Errors the program can use

```
{"category": "Billing", "urgency": "low", "order_id": null}
- category: Input should be 'billing', 'technical', 'account', 'shipping' or 'refund'

{"category": "billing", "urgency": "low", "order_id": "12345", "notes": "x"}
- order_id: String should match pattern '^A\d{4}$'
- notes: Extra inputs are not permitted
```

These messages go back to the model in the repair request, and into logs.

### The schema for the API

`api_schema()` turns `TicketAnswer` into the form structured-output APIs expect: every property required, `additionalProperties: false`, and the `pattern` removed, because pattern support varies. The pattern is still enforced by `TicketAnswer` after the reply arrives.

### The real API

`ask_claude_structured` sends the schema with `output_config.format` on the Claude API, checks for `refusal` and `max_tokens` stop reasons, and validates the text with `TicketAnswer`. It also turns on the API's server-side fallback, which re-runs the request on another model if a safety classifier declines it. It needs `uv sync --extra claude` and credentials and costs money, so the tests do not call it. The Python SDK also offers `client.messages.parse(..., output_format=TicketAnswer)`, which does the validation step for you.

## In production

- **Structured outputs first**, for every model call whose output a program reads.
- **Validate anyway**, with the Pydantic model, for the rules the schema cannot express (exercise 2).
- **Log every validation failure** with the raw reply. A rising failure rate is an early warning that a prompt or model changed.
- **Cap repair attempts** and route final failures somewhere deliberate.
- **Version the schema with the prompt.** Changing a field is a breaking change for everything downstream.
- **Keep schemas small and flat.** Deeply nested, many-field schemas are harder for models to fill well. Split large extractions into several calls when quality suffers.
- **Watch `max_tokens`** for long structured outputs: a truncated JSON object is invalid.

## Pitfalls

- **`json.loads` on raw replies** and a crash the first time a model adds a sentence.
- **Lenient parsing that guesses content**: mapping unknown labels to the nearest valid one hides errors.
- **Optional facts without `null`**, and then invented values.
- **Ignoring stop reasons**: a refusal or truncation is not a JSON error.
- **Unlimited repair loops.**
- **Trusting structure as correctness.** Valid is not right.
- **Schema and prompt out of step**: keys named differently in each.

## Exercises

See [exercises.md](exercises.md). Solutions: [structured_output_solutions.py](structured_output_solutions.py).

## Quiz

1. What does constrained decoding guarantee, and what does it not?
2. Why `extra="forbid"`?
3. Why must the brace-matching extractor track strings?
4. What should a repair request contain?
5. In the experiment, why could extraction not help when the keys were not named?
6. A pipeline needs repair on 40% of requests. What does that tell you?

<details>
<summary>Answers</summary>

1. That the reply parses and matches the schema's structure. Not that values are correct, not rules beyond the supported schema, and not completion if the reply is truncated or refused.
2. So unexpected keys are noticed as errors instead of being silently ignored.
3. A brace inside a string value would otherwise be counted and end the object early.
4. The model's previous reply and the specific validation errors, with a request for only the corrected output.
5. The JSON was well formed; the key names were wrong. That is a content error, which only the model can fix.
6. The prompt or schema is unclear. Fix it; repair is costing 40% extra requests.

</details>

## Interview questions

1. **How do you get reliable JSON from an LLM?** Use the API's structured-output feature with a schema, describe the format in the prompt, validate every reply with a typed model, and repair or route failures.
2. **What can go wrong even with structured outputs?** Wrong values, rules the schema cannot express, truncation at `max_tokens`, refusals, and schema features the API does not support.
3. **Design the error handling for an extraction pipeline.** Validate; on failure, repair once or twice with specific errors; log the raw reply; send persistent failures to a review queue; alert on a rising failure rate.
4. **When is lenient parsing acceptable?** For harmless differences such as case or whitespace on labels; never for mapping unknown values onto valid ones.
5. **How do you represent "not present" in an extraction schema?** A nullable field, an explicit instruction to use null, and tests on inputs that lack the field.
6. **Why keep the schema in code rather than in the prompt text?** One definition produces both the API schema and the validator, so they cannot drift apart, and it is versioned and tested like code.
