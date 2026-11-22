# Exercises: 6.3 Structured output

Solutions are in [structured_output_solutions.py](structured_output_solutions.py).

## 0. By hand

For each reply, say whether `TicketAnswer` accepts it, and if not, which error a repair request should report.

1. `{"category": "refund", "urgency": "high", "order_id": "A0042"}`
2. `{"category": "refund", "urgency": "High", "order_id": "A0042"}`
3. `{"category": "refund", "urgency": "high"}`
4. `{"category": "refund", "urgency": "high", "order_id": null, "confidence": 0.9}`
5. ```` ```json\n{"category": "refund", "urgency": "high", "order_id": null}\n``` ````

<details>
<summary>Answers</summary>

1. Accepted.
2. Rejected: urgency must be `'high'` or `'low'`.
3. Rejected: `order_id` is required (it may be null, but it must be present).
4. Rejected: `confidence` is not permitted.
5. Rejected by `json.loads` on the raw text; accepted after extraction.

</details>

## 1. Tolerant, not credulous

Write `LenientTicketAnswer`, which lower-cases and trims `category` and `urgency` before validation. Show it accepts `" Billing"` and still rejects `"payments"`. Why is the first change safe and mapping `"payments"` to `"billing"` not?

<details>
<summary>Answer</summary>

Case and whitespace carry no meaning, so normalizing them cannot change the answer. Mapping an unknown label to a known one is a guess about what the model meant, and it hides a real error that should be counted and fixed.

</details>

## 2. Rules a schema cannot express

Write `CheckedAnswer` with a model validator: a refund ticket must include an order number. What should the program do when the model, correctly, reports a refund ticket with no order number?

<details>
<summary>Answer</summary>

Not repair: the model was right that there is no number. This rule is about the business process, so the program should route the ticket to a step that asks the customer for the order number. Separate "the output is malformed" from "the output is valid but the case needs different handling".

</details>

## 3. Many items at once

Write an `Extraction` model holding a list of `TicketAnswer`s and print its schema. When would you extract many items in one call, and when one per call?

## 4. What repair costs

Write `expected_requests(p_first, p_repair, max_attempts)`, returning the expected number of requests per item and the probability of ending valid. Compare a first-attempt success rate of 0%, 50% and 95%, with repairs succeeding 95% of the time and three attempts allowed.

<details>
<summary>Answer</summary>

2.05, 1.52 and 1.05 requests per item, each ending valid more than 99.7% of the time. Repair rescues almost everything at any starting rate, so a pipeline can look fine on success rate while doubling its cost. Track requests per item as well as success.

</details>

## 5. Truncation

Write a test showing that a reply cut off in the middle of the JSON gives a clear error, and change `ask_with_repair` so that it does not send a truncated reply back for repair but retries with a higher `max_tokens`. (With `MockLLM`, a long scripted reply and a small `max_tokens` produce `stop_reason == "max_tokens"`.)

## 6. Stretch: the real API

With the user's agreement to the cost, call `ask_claude_structured` on 50 tickets and compare with the offline repair path: share valid, accuracy and requests per ticket.
