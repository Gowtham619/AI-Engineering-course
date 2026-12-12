# Exercises: 9.1 What an agent is

Solutions are in [agent_or_workflow_solutions.py](agent_or_workflow_solutions.py).

## 0. By hand

For each feature, choose one call, augmented call, workflow or agent, and say why.

1. Translate product descriptions into French.
2. Answer questions about the returns policy from a 3-page policy document.
3. Process expense reports: extract fields, check them against fixed rules, approve or flag.
4. Help a developer fix a failing test in an unfamiliar repository.
5. Each step of a 6-step task succeeds 98% of the time. How often does the task succeed? How reliable must each step be for the task to succeed 95% of the time?

<details>
<summary>Answers</summary>

1. One call per description: the input contains everything needed.
2. An augmented call: retrieve the relevant sections (or include the whole document if it fits) and answer.
3. A workflow: the steps and rules are known in advance; put the rules in code.
4. An agent: which files to read, which commands to run and what to change depend on what each step finds.
5. 0.98⁶ ≈ 0.886. For 95%: p = 0.95^(1/6) ≈ 0.9915.

</details>

## 1. A hybrid

Write `hybrid(task, shop)`: route the seven known request types to the workflow and everything else to the agent, counting the router call. Compare success, calls and tokens with the workflow and the agent.

## 2. Reliability budgets

Write `max_steps_for(p, target)`, the longest task that still succeeds with probability at least `target`, and `required_reliability(steps, target)`. What does a 20-step task need for 90% success?

## 3. Slip rate

Write `slip_sweep(tasks, slips)`: run the agent with SimAgent's `slip` set to each value on the multi-step tasks (`cancel_all`, `priciest_item`, `total_spent`) and report success. How does the curve compare with *p*ⁿ?

## 4. With a real model (optional, costs money)

With `AICOURSE_LLM=claude` and `uv sync --extra claude`, run the agent with `ClaudeToolModel()` from `aicourse.tooluse` instead of `SimAgent()` on ten tasks. Compare success and tokens with the simulated agent. Which of SimAgent's rules did the real model follow, and which not?
