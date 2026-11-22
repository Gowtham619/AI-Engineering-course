# Exercises: 6.4 Tool use

Solutions are in [support_tools_solutions.py](support_tools_solutions.py).

## 0. By hand

1. Write the full message list (roles and block types) for a conversation in which the user asks about two orders, the model calls `lookup_order` twice in parallel, one call fails, and the model answers.
2. Rewrite this tool definition so a model would use it correctly: name `send`, description "Sends it.", arguments `to` (string), `body` (string).
3. A tool loop has a 10-step limit. Each model turn takes 2 s and each tool call 0.5 s. A request needs 4 turns with 3 parallel tool calls in each of the first three. How long does it take with parallel calls, and without?

<details>
<summary>Answers</summary>

1. user (text); assistant (`tool_use` c0, `tool_use` c1); user (`tool_result` c0, `tool_result` c1 with `is_error: true`); assistant (text).
2. `send_email`: "Send an email to a customer. Use it only when the user has asked you to send a message, and after showing them the text. This sends immediately and cannot be undone." Arguments: `to` — "the customer's email address, exactly as it appears in their account"; `body` — "the full plain-text message".
3. Parallel: 4 × 2 + 3 × 0.5 = 9.5 s. Sequential: 8 + 9 × 0.5 = 12.5 s.

</details>

## 1. Truncate large results

Write `truncated(tool, max_chars)`, which wraps a tool so that long results are cut and the model is told by how much. Why tell it?

<details>
<summary>Answer</summary>

So the model knows it has not seen everything and can ask a narrower question. Silently truncated data looks complete and leads to confident wrong answers.

</details>

## 2. Timeouts

Write `with_timeout(tool, seconds)`. A timed-out call should become an error result, not hang the loop. What should the error message tell the model?

## 3. An audit trail

Write `audited(tool, log)`, recording the tool, the arguments, success or the error. Add it to `issue_refund` and run the lesson's refund scenario. What would you add before using this log for a real financial audit?

<details>
<summary>Answer</summary>

Who requested it (user and session), the approval decision and who approved it, the result, a timestamp from a trusted clock, and storage that cannot be edited after the fact.

</details>

## 4. Dry runs

Write `dry_run(tool)` for tools with side effects. Use it to build an approval screen: run the loop in dry-run mode, show the planned actions, and only on approval run them for real.

## 5. Limits in the tool

Add a rule to `issue_refund`: refunds above $200 need a manager. Enforce it in the tool, returning a clear error. Write a test showing that no prompt wording can bypass it.

## 6. Repeated calls

Change `run_tool_loop`, or wrap it, to detect the same tool called with identical arguments three times in a row, and stop with a distinct reason. Test it with `ScriptedToolModel`.

## 7. Stretch: a real model

With the user's agreement to the cost, run the lesson's scenarios with `ClaudeToolModel` in place of `SupportPolicy`. Does it call both lookups in parallel? How does it phrase the answer after the failed lookup? Does it ever try to refund without being asked?
