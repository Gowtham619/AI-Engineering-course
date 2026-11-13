# Exercises: 0.4 Your first LLM call

Try each exercise before opening [first_call_solutions.py](first_call_solutions.py). Use `MockLLM` in your tests.

## 1. Trim the history

Write `trim_history(messages, max_tokens)` that returns the most recent messages whose combined size fits in `max_tokens`. Use `estimate_tokens` from `aicourse.llm` to size each message. The result must start with a `user` message, because the API rejects a conversation that starts with the assistant.

Then think about what this loses. In the "My name is Sam" conversation, what happens once the first message is trimmed away? Lesson 10.3 covers better strategies.

## 2. Retry with backoff

Write `ask_with_retry(llm, question, attempts=3, base_delay=1.0, sleep=time.sleep)` that retries when the call raises `LLMError`, waiting `base_delay`, then twice that, then four times that between attempts. Re-raise after the final attempt.

Take `sleep` as a parameter so your tests can pass a fake and run instantly. `MockLLM(fail_times=2)` fails twice and then succeeds.

Why should the delay grow instead of staying constant?

<details>
<summary>Answer</summary>

Failures such as rate limits and overload are caused by too many requests. Retrying immediately, from many clients at once, keeps the service overloaded. Growing delays back off the load; production implementations also add random jitter so clients do not retry in step.

</details>

## 3. Cost of a conversation

Write `conversation_cost(turn_tokens, input_price, output_price)` where `turn_tokens` is a list of `(input_tokens, output_tokens)` per turn and prices are per million tokens.

Use it to reproduce the lesson's ten-turn example (100-token user messages, 200-token replies) at $4 and $20. What does the conversation cost? What would it cost if history were not re-sent?

<details>
<summary>Answer</summary>

Input is 14,500 tokens and output is 2,000: (14,500 × 4 + 2,000 × 20) / 1,000,000 = $0.098. Without re-sent history the input would be 1,000 tokens, for $0.044. More than half the bill is history.

</details>

## 4. Compare the mock with a real model

Needs an API key. Run `first_call.py` with `AICOURSE_LLM=claude` and note:

1. The real input and output token counts for the first question. How close was the four-characters-per-token estimate?
2. Run it three times. Is the answer identical each time?
3. Call `complete` with `max_tokens=20` on a question that needs a long answer. What is the stop reason, and what does the text look like?

## 5. Stretch: a second adapter

Write an adapter class for another model provider, or for a model running locally, that implements the `LLM` protocol, and register it in `get_llm`. Your `first_call.py` should run against it with no other changes. This is the test of whether the interface is really provider-agnostic.
