# 9.2 The agent loop from scratch

**Time:** about 3 hours. **Prerequisites:** 9.1, 6.4 (tool use). **Needs:** nothing beyond the base install.

**After this lesson you can:**

- Write an agent loop in plain Python: model, tools, observations, stop
- Add the stop conditions production loops need (step limit, repeated-call detection, token and time budgets) and measure what each costs and saves
- Explain why an agent's token use grows faster than its number of steps
- Record a trajectory of every step, and truncate or compact tool results without breaking the agent

## Why it matters

Every agent framework (LangGraph, the Claude Agent SDK, the OpenAI Agents SDK, CrewAI) is this loop with extras. If you can write it yourself, you can debug any of them, and you know which extras matter: most agent incidents in production are a loop that did not stop, a bill nobody expected, or a context full of tool output. This lesson builds the loop, then breaks it on purpose.

## Concept

```
            +-------------------------------------------+
            v                                           |
task --> [model] --tool calls--> [run tools] --results--+
            |
            +--no tool calls--> answer
```

Four steps repeat: the model **decides**; if it asked for tools, your code **acts** (runs them); the results go back as **observations**; the model decides again. It stops when the model replies without a tool call.

That loop on its own is dangerous. A production loop also needs:

| Mechanism | What it prevents | Typical setting |
|---|---|---|
| Step limit | Endless loops | 10 to 50 model calls, by task type |
| Repeated-call detection | Retrying the same failing call | Stop (or intervene) after 2 to 3 identical failures |
| Token budget | Runaway cost | A per-task budget from your cost model |
| Wall-clock limit | Hung tools, slow loops | Seconds to minutes |
| Errors as results | One bad call crashing the run | Always: catch, return `is_error` |
| Result truncation | One huge result filling the context | A few thousand characters, with a note |
| A trajectory | Undebuggable failures | Every model and tool call, with tokens and timings |

**Tokens grow faster than steps.** A model is stateless: each call sends the system prompt, the tool definitions and the whole history so far. If a call adds *h* tokens of history, call *k* sends roughly *base + k·h*, so a run of *n* calls costs about *n·base + h·n²/2*. Doubling the steps more than doubles the tokens.

**Every limit is a trade-off.** A limit stops some runs that would have recovered. You are choosing between a slightly lower success rate and a bounded worst case. Measure both.

## Build it from scratch

[agent_loop.py](agent_loop.py) starts with `minimal_loop`, about twenty lines:

```python
def minimal_loop(model, system, task, tools, max_steps=10):
    by_name = {t.name: t for t in tools}
    messages = [{"role": "user", "content": task}]
    for _ in range(max_steps):
        turn = model.step(system, messages, tools)                  # 1. the model decides
        messages.append({"role": "assistant", "content": turn.content})
        if not turn.tool_calls:                                     # 2. no tool call: it has answered
            return turn.text, messages
        results = []
        for call in turn.tool_calls:                                # 3. act: run every requested tool
            try:
                output = json.dumps(by_name[call.name].function(**call.input))
                results.append({"type": "tool_result", "tool_use_id": call.id, "content": output})
            except Exception as e:                                  # errors go back to the model, never up
                results.append({"type": "tool_result", "tool_use_id": call.id, "content": f"Error: {e}", "is_error": True})
        messages.append({"role": "user", "content": results})       # 4. observe: all results in one message
    return "", messages
```

The message shapes are the Claude API's (lesson 6.4), so the same loop runs `SimAgent` or a real model. `aicourse.agent.run_agent` is this loop with the mechanisms in the table: `Limits(max_steps, max_tokens, max_seconds, max_repeats, max_result_chars)`, guards and approval (lesson 9.10), and a `Trajectory` that records every step and saves as JSON lines. Read [src/aicourse/agent.py](../../../../src/aicourse/agent.py) alongside this lesson; it is about 150 lines.

The model is SimAgent (lesson 9.1), whose rules include repeating a call it cannot fix and forgetting results that are removed from the history. Treat the numbers as the shape of each effect.

```bash
uv run python tracks/09-agents-and-agentic-ai/lessons/02-the-agent-loop/agent_loop.py
```

### Stop conditions

To provoke loops, the tools return bare errors (`Invalid request.`) and SimAgent fixes a bad argument after such an error only 10% of the time (rule 3). All 59 tasks, three seeds:

```
  loop                           success  model  tokens     max    total  stops
  no real limit (50 steps)         0.977   4.45    6471   95378  1145425  {'answered': 177}
  step limit 12                    0.927   3.92    4988   22914   882898  {'answered': 168, 'step_limit': 9}
  step limit 12 + repeat stop      0.864   3.15    3636    9300   643506  {'answered': 156, 'repeated_call': 21}
  + token budget 6k                0.859   3.14    3608    7089   638689  {'answered': 155, 'repeated_call': 20, 'token_limit': 2}
```

- **With no real limit, success is highest and the worst run costs 95,378 tokens**, 15 times the mean. Given enough retries, a 10% fix rate eventually succeeds; you pay for every retry, each with the whole history.
- **The limits cut total tokens by 44%** (1.15M to 0.64M) **and the worst case by a factor of ten**, at a cost of 11 points of success. The repeat detector does most of the work: 21 runs stopped after the third identical failure.
- **The token budget barely binds** once the repeat detector is on. It is a backstop for loops the other detectors miss, not the main control.

From the solutions, the same runs as percentiles of tokens per task:

```
no limit               p50 3353, p95 21273, p99 75678, max 95378, mean 6471
step 12 + repeat stop  p50 3305, p95 6454, p99 8003, max 9300, mean 3636
```

The median is unchanged: limits do not touch normal runs. They remove the tail, and the tail is where the money goes. That makes the right trade-off a business decision: what is a recovered task worth compared with the tokens spent recovering it? The better fix is upstream: helpful error messages raise the fix rate (lesson 9.3), so fewer runs loop in the first place.

### Tokens grow with every call

Input tokens of each model call in one `priciest_item` run:

```
  [975, 1069, 1249, 1883]  total 5176; tool definitions alone: 824 per call
```

The tool definitions (824 tokens) are sent on every call, and each call carries the history before it; the jump to 1,883 is five order records arriving at once. Four calls cost 5,176 input tokens, not 4 × 975. Prompt caching (lesson 6.5) makes the repeated prefix cheaper but not free.

### Truncating results

Here `list_orders` returns whole orders (items, prices, addresses), and `run_agent` cuts every result to a cap:

```
  cap  8000 characters: success 0.957, tokens 5436
  cap  2000 characters: success 0.957, tokens 5436
  cap  1000 characters: success 0.785, tokens 6592
  cap   500 characters: success 0.290, tokens 10188
  concise results, no cap hit: success 0.957, tokens 5000
```

A cap is safe while it is above the size of the results the agent needs. Below that, records are silently missing (the truncation note says how many characters were cut, but not which orders), and the agent decides from part of the data. Tokens *rise* as the cap shrinks: with broken results the agent retries and explores other tools. The fix is not a bigger cap but smaller results: return the four fields the task needs (the "concise" row) or page through long lists (lesson 9.3).

### Compaction can break the agent

The solutions replace every old tool result over 200 characters with a stub, `[old result removed, 412 characters]`, before each model call:

```
full history                   success 0.966, tokens 3653, runs hitting the step limit 0
stub results over 200 chars    success 0.729, tokens 7199, runs hitting the step limit 9
```

Compaction meant to save tokens *doubled* them and cost 24 points of success. The agent still needed the customer ID and the order list, found them gone, looked them up again, and lost them again. Compaction has to keep the facts the task still needs (IDs, decisions, totals) and drop only what it does not (lesson 9.6 covers memory properly).

### A trajectory

```
  model  1 tool calls                                                       975 in   11 out
  tool   find_customer({"name": "Lucas Dube"})
  model  1 tool calls                                                      1069 in   10 out
  tool   list_orders({"customer_id": "C04"})
  model  5 tool calls                                                      1249 in   48 out
  tool   get_order({"order_id": "A1013"})
  ...
  model  Order A1013 contains the most expensive item, the Pulse headph    1883 in   20 out
  stopped: answered; 4 model calls, 7 tool calls, 5265 tokens
```

The third model call asks for five `get_order` calls at once: independent calls in one turn. From the solutions, forcing one call per turn on `priciest_item` and `cancel_all` tasks:

```
parallel             success 0.867, model calls 4.73, tokens 5937
one call per turn    success 0.867, model calls 6.00, tokens 7776
```

Same success, 27% fewer model calls and 24% fewer tokens with parallel calls. `run_agent --save` appends the trajectory to `runs.jsonl`; lesson 9.10 evaluates trajectories like this one.

## In production

- **Set limits per task type** from measured distributions (p95, p99 of steps and tokens), not guesses, and alert when runs hit them.
- **On a limit, fail gracefully**: return what was found, say what was not done, and hand over to a person. Never leave a half-finished side effect unreported.
- **Record trajectories for every run** (Langfuse, LangSmith, OpenTelemetry; Track 11). Agent bugs are visible only in trajectories.
- **Put timeouts on tools as well as on the loop.** A hung HTTP call stalls everything.
- **Keep results small at the source** rather than truncating afterwards.
- **Use prompt caching** for the system prompt and tool definitions, which repeat on every call.
- **Compact deliberately**: summarise into facts the task needs, keep IDs and decisions, test compaction on your task suite.

## Pitfalls

- **No step limit, or a limit with no alert.**
- **Raising tool errors out of the loop**, killing the run, instead of returning them as results.
- **Counting steps instead of tokens.** Cost grows with the square of the steps.
- **Truncating results the agent needs**, silently.
- **Compacting away IDs and decisions**, causing re-lookups and loops.
- **Splitting parallel results** across several messages (the API expects them together).

## Exercises

See [exercises.md](exercises.md). Solutions: [agent_loop_solutions.py](agent_loop_solutions.py).

## Quiz

1. What are the four steps of the agent loop?
2. Why does a run of 2n model calls cost more than twice a run of n?
3. Which stop condition did most of the work in the experiment, and what did it cost?
4. Why did success *rise* when the limits were removed, and why is that not a reason to remove them?
5. Why did tokens go up when results were truncated to 500 characters?
6. Why did compaction double the tokens?

<details>
<summary>Answers</summary>

1. The model decides; your code runs the requested tools; the results go back as observations; repeat until the model answers without a tool call.
2. Each call resends the whole history, so call k costs about base + k·h tokens; the total grows roughly with the square of the number of calls.
3. The repeated-call detector: it stopped 21 runs after three identical failures, cutting total tokens by 44% and the worst run tenfold, at a cost of 11 points of success.
4. Runs that keep retrying eventually succeed, but at a huge and unbounded cost (95,378 tokens for one task). The limit trades a few recoverable tasks for a bounded worst case.
5. With broken results the agent could not find what it needed, so it retried and tried other tools, each call resending a growing history.
6. The stubs removed facts the agent still needed (customer IDs, order lists), so it looked them up again, and the new results were removed again.

</details>

## Interview questions

1. **Write an agent loop on a whiteboard.** Messages list; loop: call the model with system, messages and tools; append its turn; if no tool calls, return; run each call, catching errors as results; append all results in one user message; stop at a step limit.
2. **How do you stop an agent from looping forever?** A step limit, detection of repeated identical calls, a token budget and a wall-clock limit, plus helpful error messages so the model can fix its calls.
3. **Why do agents get expensive?** Every call resends the system prompt, tool definitions and history; tokens grow roughly quadratically with steps, and a few runaway runs dominate the bill.
4. **How do you handle huge tool outputs?** Return less at the source (selected fields, pagination, summaries), truncate with a note as a backstop, and never truncate silently.
5. **What do you log for an agent?** Every model call (input and output tokens, latency, stop reason) and tool call (name, arguments, result size, error, latency), linked as one trajectory per task.
