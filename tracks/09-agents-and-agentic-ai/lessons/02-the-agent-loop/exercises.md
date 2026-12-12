# Exercises: 9.2 The agent loop from scratch

Solutions are in [agent_loop_solutions.py](agent_loop_solutions.py).

## 0. By hand

A system prompt is 200 tokens and the tool definitions 800. Each model call adds 150 tokens of history (its tool call plus the result) for the next call.

1. How many input tokens do 5 model calls cost in total?
2. And 10 model calls?
3. With prompt caching, cached input costs a tenth of the normal price. If the system prompt and tool definitions are cached, what is the cost of 10 calls in "full-price token equivalents"?

<details>
<summary>Answers</summary>

1. Call k (from 0) sends 1000 + 150k: 5 × 1000 + 150 × (0+1+2+3+4) = 5000 + 1500 = 6,500.
2. 10 × 1000 + 150 × 45 = 16,750: 2.6 times the cost of 5 calls for twice the calls.
3. The cached 1,000 tokens per call cost 100 equivalents: 10 × 100 + 6,750 = 7,750.

</details>

## 1. Parallel calls

Write `OneCallPerTurn`, a wrapper that keeps only the first tool call of each model turn, and compare model calls, tokens and success with the unwrapped agent on `priciest_item` and `cancel_all` tasks.

## 2. The tail

Write `tail_report(tasks, limits)` returning the p50, p95, p99 and maximum tokens per task, for the loop with bare errors and `fix_bare=0.1`. Compare no limit with a step limit plus repeat detection. Which percentiles change?

## 3. Compaction

Write `Compacting`, a wrapper that replaces every tool result older than the latest turn and longer than 200 characters with a stub before each model call. Measure success, tokens and step-limit hits. Then change it to keep results that contain IDs the task still needs. What happens?
