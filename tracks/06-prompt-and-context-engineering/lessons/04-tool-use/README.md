# 6.4 Tool use

**Time:** about 4 hours. **Prerequisites:** 1.6 (concurrency), 6.3. **Needs:** nothing beyond the base install; a real model for the last section.

**After this lesson you can:**

- Explain how function calling works, message by message
- Write tool definitions a model uses correctly
- Build the tool loop, with parallel calls, error results and a step limit
- Make tools with side effects safe: approval, idempotency, auditing

## Why it matters

A model on its own can only produce text. With tools, it can look up an order, search documents, run code, send a message, refund a payment. Tool use is what turns a model into a component of a working system, and it is the foundation of every agent in Tracks 11 and 12.

It is also where model mistakes stop being wrong words and become wrong actions. A misread order number in a reply is a bad answer. The same misread number passed to `issue_refund` refunds the wrong customer. The design of the tools, and of the loop around them, decides which of those you get.

## Concept

### How it works

You never let the model run anything. You describe your functions; the model *asks* for a call; your code decides whether to run it and sends the result back.

1. **Request.** You send the conversation plus a list of tool definitions: name, description and a JSON schema for the arguments.
2. **The model asks.** If it wants a tool, its reply contains `tool_use` blocks, each with an ID, a tool name and arguments, and the stop reason is `tool_use`.
3. **You run it.** Your code validates the arguments, runs the function and builds a `tool_result` block carrying the same ID.
4. **You send the result back** in a new user message, and call the model again.
5. **Repeat** until the model replies without asking for a tool.

```
user:       Where are orders A7311 and A7890?
assistant:  [tool_use id=c0 lookup_order {"order_id": "A7311"}]
            [tool_use id=c1 lookup_order {"order_id": "A7890"}]
user:       [tool_result c0: {"status": "processing", ...}]
            [tool_result c1: {"status": "delivered", ...}]
assistant:  A7311 is still being processed; A7890 was delivered.
```

### Tool definitions are prompts

The model chooses tools by reading their names, descriptions and argument descriptions. Those are prompts, and the patterns of lesson 6.2 apply:

- **Name it as an action**, `lookup_order`, not `orders` or `data`.
- **Say what it does and when to use it**: "Use this whenever the customer mentions an order number."
- **Describe every argument**, with the expected format and an example: "an 'A' followed by four digits, such as A1234."
- **Use enums** for fixed choices.
- **For tools that change things, say when *not* to use them**: "Use it only when the customer has asked for a refund."
- **Fewer, clearer tools beat many overlapping ones.** If two tools could plausibly answer the same request, the model will sometimes pick the wrong one.

**Strict mode** (`strict: true` on the Claude API) constrains the generated arguments to the schema, as structured outputs do for replies (lesson 6.3). Validate anyway: the schema cannot express that an order exists.

### Parallel calls

A model can ask for several tools in one turn. Run them concurrently and return all results together, in one user message. Splitting them across messages discourages the model from making parallel calls later.

### Errors are results

When a tool fails (unknown order, bad arguments, a timeout, an exception), do not raise and do not drop the call. Return a `tool_result` with `is_error: true` and a message the model can act on. A good error says what went wrong and what to do: "no order 'A0000'; check the number with the customer." Models handle a clear error well: they retry with corrected arguments or tell the user.

### Guard rails on the loop

- **A step limit.** Models can loop: calling the same tool repeatedly or retrying something that cannot succeed. Stop after a fixed number of turns.
- **Check the stop reason** every turn: `max_tokens` means a call may be cut off; `refusal` means stop.
- **A time and cost budget** for the whole loop.
- **Log every call.**

### Tools with side effects

For anything that changes the world (sending, paying, deleting, booking):

- **Require approval** from a person, or at least from deterministic code that checks the rules, before running it.
- **Make it idempotent**: running the same request twice must not act twice. Models retry, networks fail, loops repeat.
- **Least privilege**: the tool can do only what the task needs. A support assistant's refund tool should refund only the customer's own orders, up to a limit, enforced in the tool, not in the prompt.
- **Audit** every call: who, what, when, result.

The model's judgement is not a security boundary. Any rule that must hold goes in code.

## Build it from scratch

The loop is in the shared package, [src/aicourse/tooluse.py](../../../../src/aicourse/tooluse.py), because the agent tracks reuse it. This lesson's tools and experiments are in [support_tools.py](support_tools.py).

### Tool definitions from functions

The `@tool` decorator builds the definition from the function's type hints and docstring, so code and description cannot drift apart:

```python
@tool
def lookup_order(order_id: str) -> dict:
    """Look up an order's status and total. Use this whenever the customer mentions an order number.

    Args:
        order_id: The order number, an "A" followed by four digits, such as A1234.
    """
```

becomes `{"name": "lookup_order", "description": "...", "input_schema": {"type": "object", "properties": {"order_id": {"type": "string", "description": "..."}}, "required": ["order_id"], "additionalProperties": false}, "strict": true}`. `Literal` types become enums and `str | None` becomes a nullable field.

### The loop

```python
for step in range(1, max_steps + 1):
    turn = model.step(system, messages, tools)
    messages.append({"role": "assistant", "content": turn.content})
    if turn.stop_reason in ("max_tokens", "refusal"):
        return ...
    if not turn.tool_calls:
        return ...                                               # the answer
    results = execute_all(turn.tool_calls, registry, parallel, approve)
    messages.append({"role": "user", "content": results})        # all results in one message
return ...                                                       # step limit reached
```

`execute` never raises: an unknown tool, invalid arguments, a declined approval or an exception each becomes an error result.

The model in the experiments is `SupportPolicy`, a few rules that behave the way a well-prompted model should, so the loop can run offline and the tests can check every message. `ClaudeToolModel` implements the same `step` method on the real API: it sends the tool definitions with `strict: true`, and appends the response content back to the history unchanged, as the API requires. Swap it in to run the same loop on Claude.

```bash
uv run python tracks/06-prompt-and-context-engineering/lessons/04-tool-use/support_tools.py
```

### Measured

```
answer: {"order_id": "A7311", "status": "processing", ...} {"order_id": "A7890", "status": "delivered", ...}
2 model turns, 2 tool calls, stopped: answered
4 tool calls taking 0.3 s each, one after another: 1.22 s
4 tool calls taking 0.3 s each, in parallel: 0.31 s
```

These timings are real. In an agent, tool calls are often the slow part: a database query, a search, an HTTP request. Running one turn's calls concurrently cut the time four times here.

```
unknown order -> Sorry, I could not do that: Error: KeyError: "no order 'A0000'; check the number with the customer"
looping model -> stopped: step_limit
```

### A refund, safely

```
refund, approval refused -> ... The user declined this action. Do not retry it; explain what you would have done.
  refunds issued: []
refund, approved -> ... {"order_id": "A1663", "refunded": true, "amount": 41.63, "reason": "late"}
same request again -> ... {"order_id": "A1663", "refunded": true, "amount": 0.0, "note": "already refunded"}
  refunds issued: ['A1663']
```

The same request run twice refunded once. The refund tool checks its own state; it does not rely on the model remembering.

### Linting tool definitions

```
lint data: ['data: name should be verb_noun in snake case, like lookup_order',
            'data: description is too short to say what it does and when to use it',
            "data: argument 'x' has no description"]
```

The solutions add four wrappers worth having on every production tool: truncating large results, timeouts, an audit log, and a dry-run mode for side effects.

## In production

- **Use the SDK's tool runner** when it fits. The Anthropic Python SDK's `client.beta.messages.tool_runner` with `@beta_tool` runs this loop for you; write the loop yourself when you need control it does not give.
- **Return all parallel results in one message**, and mark failures with `is_error`.
- **Keep results small and relevant.** Return the fields the model needs, not whole database rows. Large results crowd the context (lesson 6.5).
- **Enforce permissions in the tool**, never in the prompt.
- **Server-side tools** (web search, code execution) run on the provider's side and need no loop of yours. Your own tools always do.
- **MCP** (Track 12) is a standard way to package tools so that many applications can use them.
- **Evaluate tool use**: for a set of requests, did the model call the right tools with the right arguments, in a sensible number of steps (Track 10)?

## Pitfalls

- **Vague tool descriptions**, and then the model using the wrong tool.
- **Raising exceptions out of the loop** instead of returning error results.
- **No step limit.**
- **Side effects without approval or idempotency.**
- **Trusting arguments because the schema is strict.** Strict means well formed, not correct or permitted.
- **Enormous tool results** that fill the window.
- **Too many overlapping tools.**
- **Splitting parallel results** across several messages.

## Exercises

See [exercises.md](exercises.md). Solutions: [support_tools_solutions.py](support_tools_solutions.py).

## Quiz

1. Does the model execute tools? Who does?
2. What links a `tool_result` to the call it answers?
3. Why return an error as a result instead of raising?
4. What two properties should a refund tool have before a model can call it?
5. Why send all parallel results in one message?
6. What does `strict: true` guarantee about tool arguments, and what does it not?

<details>
<summary>Answers</summary>

1. No. The model asks; your code decides whether to run the function, runs it and returns the result.
2. The `tool_use_id`, which must equal the ID of the `tool_use` block.
3. The model can read the error and recover, by retrying with fixed arguments or telling the user; an exception just ends the conversation.
4. Approval before it acts, and idempotency so a repeated call cannot refund twice. Also an audit log and limits enforced in code.
5. It is the expected format; splitting them discourages the model from making parallel calls.
6. That the arguments match the schema: right keys, types and enum values. Not that the values are correct, exist, or are permitted.

</details>

## Interview questions

1. **Walk through a tool-calling round trip.** Definitions sent with the request; the model replies with `tool_use` blocks and stop reason `tool_use`; the application validates and runs them; results go back as `tool_result` blocks in a user message; the model continues.
2. **How do you design a good tool?** An action name, a description of what it does and when to use it, described and typed arguments with enums, small focused results, clear errors, and side-effect safeguards enforced in code.
3. **How do you make an agent that can issue refunds safe?** Approval for each refund, idempotency keys, per-customer and per-amount limits in the tool, least-privilege credentials, an audit log, and an evaluation of refund decisions.
4. **The model keeps calling the same tool in a loop. What do you do?** A step limit, better error messages so it can see why it is failing, a check for repeated identical calls, and a prompt or tool description that says when to stop.
5. **Why do tool calls dominate an agent's latency, and how do you reduce it?** Each call is I/O; run independent calls in parallel, cache results, and return less data.
6. **What belongs in a tool's error message?** What failed, why, and what the model should do next.
