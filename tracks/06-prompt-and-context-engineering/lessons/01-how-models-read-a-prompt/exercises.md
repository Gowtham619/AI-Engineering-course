# Exercises: 6.1 How models read a prompt

Solutions are in [prompt_anatomy_solutions.py](prompt_anatomy_solutions.py).

## 0. By hand

1. A chat has a 1,000-token system prompt. Each user message is 50 tokens and each reply 150. How many input tokens does the fourth request contain? How many input tokens have been billed after four turns?
2. A model has a 200,000-token window. The system prompt is 3,000 tokens, tools take 2,000, and you want to allow replies of up to 16,000 tokens. How many tokens are left for history and documents?
3. Which of these requests is invalid, and why? (a) user, assistant, user. (b) assistant, user. (c) user, user. (d) user, assistant.

<details>
<summary>Answers</summary>

1. The fourth request carries the system prompt, three full turns and the new question: `1,000 + 3 × 200 + 50 = 1,650`. Billed in total: `1,050 + 1,250 + 1,450 + 1,650 = 5,400`.
2. `200,000 - 3,000 - 2,000 - 16,000 = 179,000`.
3. (b): it starts with the assistant. (d) is accepted but leaves nothing to answer. (c) is accepted by the Messages API, which joins consecutive turns of the same role, though it usually means a bug.

</details>

## 1. Another template

Write `render_inst(system, messages)` for the `[INST] ... [/INST]` style used by some open models, where the system prompt goes inside the first user turn. Encode the same conversation with both templates and compare token counts. Why does it matter which template you use with an open model?

## 2. Conversations in money

Write `conversation_dollars(turns, system_tokens, user_tokens, reply_tokens, input_price, output_price, cached_fraction)`. Compute a 100-turn chat at $4 and $20 per million tokens with no caching and with 90% of input served from cache at a tenth of the price.

<details>
<summary>Answer</summary>

$9.36 and $2.26. Caching the repeated history cuts the cost by three quarters. Input dominates the bill of a long conversation, and almost all of it is repeated.

</details>

## 3. Summarize instead of drop

Write `compact_history(messages, keep_last, summarize)`, which replaces all but the last few messages with one summary turn. What can a summary keep that trimming loses? What can it get wrong?

<details>
<summary>Answer</summary>

It keeps facts from early turns (a name, an order number, a decision) that trimming throws away. It can drop or distort details, and errors in a summary persist for the rest of the conversation. Keep exact values such as IDs out of the summary's discretion: store them separately and re-insert them.

</details>

## 4. Placement, measured properly

Extend `placement_experiment` with a third arm: the instruction both before and after the document. Report each arm with a 95% interval (lesson 5.12). Which differences would you trust with 200 tickets?

## 5. A trimming bug

Construct a conversation for which `trim_history` with `keep_first=False` would return a list starting with an assistant message if the inner `while` loop were removed. Write it as a test.

## 6. Stretch: the real template

With an open model's tokenizer from Hugging Face (with the user's agreement to the download), call `apply_chat_template` on the lesson's conversation and print the result. Compare it with `render`. What does the real template add?
