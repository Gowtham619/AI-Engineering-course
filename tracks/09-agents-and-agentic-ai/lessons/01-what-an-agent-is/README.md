# 9.1 What an agent is

**Time:** about 2 hours. **Prerequisites:** 6.4 (tool use). **Needs:** nothing beyond the base install.

**After this lesson you can:**

- Say precisely what makes a system an agent, and where it sits on the autonomy spectrum
- Build the same feature three ways (one call, a workflow, an agent) and compare them on success, calls and tokens
- Explain why errors compound over steps, and estimate how reliable each step must be
- Decide when a single call or a workflow is enough, and when an agent earns its cost

## Why it matters

"Agent" is the most overused word in AI engineering. Teams build an agent when a fixed sequence of two calls would do, then fight its unpredictability and cost. Others hard-code workflows for requests that vary too much, then add a branch every week. Interviewers ask "when would you *not* use an agent?" because the answer shows whether you understand what autonomy costs.

This track uses one environment throughout: **Larkspur**, a small electronics shop with 20 customers, 64 orders, 12 products, a refund policy and eight support tools (`aicourse.shop`). There are 59 tasks of eight kinds, from "what is the status of order A1023?" (one tool call) to "cancel every unshipped order of Mei Shah and email her the list" (four or five calls, two of them with side effects). Every task has a gold answer and a gold end state, so success means the right reply *and* the right refunds, cancellations and emails, with nothing extra.

## Concept

### Definition

An **agent** is a model running in a loop, choosing its next action (usually a tool call) from what it has observed so far, until it decides the task is done. Three things together make it an agent:

1. **Tools**: it can act on or read from the world.
2. **A loop**: its output (a tool call) produces an observation that goes back in as input.
3. **Model-chosen control flow**: the model, not your code, decides which step comes next and when to stop.

A **workflow** also uses models and tools, but the control flow is code you wrote: classify, then look up, then reply. Anthropic's widely cited *Building effective agents* draws the line in the same place: workflows follow predefined code paths, agents direct their own process.

### The autonomy spectrum

| Level | What decides the steps | Example | Cost and predictability |
|---|---|---|---|
| One call | Nothing: one prompt, one reply | Answer a policy question | Cheapest, fully predictable |
| Augmented call | Code adds retrieved context or one tool result | RAG (Track 8) | Cheap, predictable |
| Workflow | Code: a fixed chain, a router, branches | Classify the ticket, run that type's procedure | Few calls, testable path by path |
| Agent | The model, in a loop | Handle any support request with eight tools | More calls, variable cost, needs limits |
| Multi-agent | Several models handing work to each other | A supervisor with specialists (lesson 9.7) | Most calls and tokens |

Move right only when the level to the left fails on your requests. Every step right buys flexibility and pays for it in cost, latency, variance and new ways to fail.

### Why errors compound

If each step of a task succeeds with probability *p*, independently, a task of *n* steps succeeds with probability *p*ⁿ. At 99% per step a 10-step task succeeds 90% of the time; at 95% per step, 60%. An agent takes more steps than a workflow, and its steps are model decisions, which are less reliable than code. That is the core argument for doing in code whatever code can do.

### The decision

Ask these questions in order:

1. **Can the prompt alone answer it?** Then use one call.
2. **Can you write the steps down in advance?** If the request types are known and each has a fixed procedure, write a workflow. A router plus procedures is cheaper, faster and easier to test.
3. **Do the steps depend on what earlier steps find, in ways you cannot enumerate?** Then an agent may be worth it. Give it limits (lesson 9.2), good tools (9.3) and evaluation (9.10).
4. **Is a wrong action expensive?** Then keep a person or deterministic checks in the loop for side effects, whatever you choose.

Most production systems are hybrids: a router sends the known, high-volume request types to workflows and the long tail to an agent.

## Build it from scratch

[agent_or_workflow.py](agent_or_workflow.py) builds one feature, "handle a support request", three ways:

- **One call**: the model answers from the system prompt (which holds the refund policy), with no tools.
- **A workflow**: a router (one model call) picks one of seven known request types; Python code runs that type's procedure (look up, apply the policy, act); a second model call phrases the reply. A request type with no procedure is escalated to a person.
- **An agent**: the model gets the eight tools and the loop decides everything.

The agent's decisions come from **SimAgent** (`aicourse.simagent`), a model written as nine rules that copy behaviours reported for real models: it picks tools by their descriptions, sometimes malforms an ID, recovers from errors better when the message says what was expected, occasionally misjudges a decision (3% of the time), sometimes stops early, and so on. The rules are in its docstring. That makes runs offline, free and repeatable, and it means **the agent's numbers show the shape of the effect, not its size** for a real model. The same code runs a real model through `ClaudeToolModel` (exercise 4). The workflow is ordinary code, so its numbers are exact.

```bash
uv run python tracks/09-agents-and-agentic-ai/lessons/01-what-an-agent-is/agent_or_workflow.py
```

### Results

```
approach       all order_sta latest_or total_spe    refund cancel_al     stock    policy priciest_  model  tools  tokens
one call      0.07      0.00      0.00      0.00      0.00      0.00      0.00      1.00      0.00   1.00   0.00     166
workflow      0.86      1.00      1.00      1.00      1.00      1.00      1.00      1.00      0.00   1.86   1.61     205
agent         0.96      1.00      0.95      0.97      0.97      0.91      1.00      1.00      0.90   3.22   2.60    3755
```

(Agent: five seeds. "tokens" is estimated input plus output tokens per task.)

- **One call** answers the four policy questions and nothing else. Every other task needs data the prompt does not have. For a request the prompt can answer, this is the right design: 166 tokens.
- **The workflow** is perfect on the seven request types it has procedures for, at 1.86 model calls and about 205 tokens a task. Its decisions are code, so it never misreads a list or misapplies the refund policy. It scores 0 on `priciest_item` ("which of Hana's orders contains the most expensive item?") because nobody wrote that procedure, and it escalates instead.
- **The agent** handles all eight kinds, including the new one, but succeeds less often on the kinds the workflow already handles perfectly (0.91 on `cancel_all`) and costs about **18 times the tokens** of the workflow. Most of that is the tool definitions and the growing history, which are sent again on every model call (lesson 9.2).

A caution about the new request type: SimAgent handles `priciest_item` because it has a rule for it. That rule stands in for a real model's ability to handle requests nobody anticipated. The experiment measures what that flexibility *costs*, not how general a real model is.

From the solutions, a **hybrid** that routes the seven known types to the workflow and the rest to the agent:

```
hybrid: all 0.98, model calls 2.46, tool calls 2.37, tokens 947
```

It is more accurate than either approach alone and costs a quarter of the agent's tokens.

### Errors compound

Agent success grouped by the length of each task's shortest solution (ten seeds), and the fit of *p*ⁿ:

```
  1 tool calls: 1.000 measured, 0.988 predicted by p^n  (170 runs)
  2 tool calls: 0.967 measured, 0.976 predicted by p^n  (150 runs)
  3 tool calls: 0.963 measured, 0.965 predicted by p^n  (80 runs)
  4 tool calls: 0.960 measured, 0.953 predicted by p^n  (50 runs)
  5 tool calls: 0.929 measured, 0.942 predicted by p^n  (70 runs)
  6 tool calls: 0.950 measured, 0.931 predicted by p^n  (20 runs)
  7 tool calls: 0.900 measured, 0.920 predicted by p^n  (10 runs)
  fitted per-step reliability p = 0.9881
```

Success falls with length, roughly as *p*ⁿ with *p* ≈ 0.988. The fit is rough (the 6-step group has only 20 runs, and steps are not truly independent), but the trend is the point. Extrapolated:

```
  p = 0.99: 10 steps 0.90, 20 steps 0.82
  p = 0.98: 10 steps 0.82, 20 steps 0.67
  p = 0.95: 10 steps 0.60, 20 steps 0.36
  p = 0.90: 10 steps 0.35, 20 steps 0.12
```

A 20-step task at 90% success needs every step to be 99.47% reliable (solutions). That is why long-horizon agents need checkpoints, verification and recovery, and why moving steps from the model into code pays off.

A trace, to see the loop:

```
an agent trace: 'Cancel every order of Mei Shah that has not shipped yet, then email them a confirmation listing the cancelled order IDs.'
   call   find_customer({"name": "Mei Shah"})
   result [{"id": "C05", "name": "Mei Shah", "email": "mei.shah@example.com", "tier": "standard"}]
   call   list_orders({"customer_id": "C05"})
   result [{"id": "A1018", "date": "2026-03-27", "status": "processing", "total": 357.0}, {"id": "A1
   call   cancel_order({"order_id": "A1018"})
   result {"cancelled": "A1018"}
   call   send_email({"customer_id": "C05", "subject": "Your cancelled orders", "body": "Dear Mei Shah, we have
   result {"sent_to": "mei.shah@example.com"}
   answer Cancelled A1018 for Mei Shah and emailed a confirmation.
```

Each call depends on the previous result: the customer ID comes from `find_customer`, the order to cancel from `list_orders`. A workflow can do this too, because the dependency is predictable. Agents earn their keep when it is not.

## In production

- **Start with the simplest level that works**, measured on real requests: one call, then a workflow, then an agent for what remains.
- **Hybrids are normal.** Route high-volume, well-understood request types to workflows; send the long tail to an agent; escalate what neither handles.
- **Count cost per task, not per call.** An agent's tokens grow with steps, tool definitions and history (lesson 9.2); price it before you ship it.
- **Put decisions that have rules into code.** The refund policy is a function in the workflow; in the agent it is a sentence in the prompt that the model can misapply (lesson 9.10 adds a deterministic guard).
- **Frameworks**: LangGraph (Track 11) makes the workflow/agent line explicit: a graph of fixed nodes and edges is a workflow; a node that loops on model-chosen tool calls is an agent. The Claude Agent SDK and OpenAI Agents SDK provide agent loops.

## Pitfalls

- **Building an agent for a fixed procedure.** You pay in tokens and reliability for flexibility you do not use.
- **Building a workflow for open-ended requests**, then adding a branch for every new case.
- **Comparing on accuracy alone.** Report model calls, tool calls, tokens, latency and their variance.
- **Ignoring compounding.** A demo on 2-step tasks says little about 15-step tasks.
- **Calling a single tool-using call "an agent".** If the model never sees its own results and decides again, it is not a loop.

## Exercises

See [exercises.md](exercises.md). Solutions: [agent_or_workflow_solutions.py](agent_or_workflow_solutions.py).

## Quiz

1. What three properties together make a system an agent?
2. What is the difference between a workflow and an agent, in one sentence?
3. Why does the agent score below the workflow on `cancel_all` although both have the same tools?
4. Where do most of the agent's tokens go?
5. A task has 12 steps and each succeeds 97% of the time. Roughly how often does the task succeed?
6. Why did the hybrid beat both the workflow and the agent?

<details>
<summary>Answers</summary>

1. Tools, a loop that feeds observations back to the model, and control flow chosen by the model.
2. In a workflow your code decides the sequence of steps; in an agent the model does.
3. Its steps are model decisions that sometimes go wrong (a malformed ID, a skipped order, an early stop), while the workflow's steps are code that always does the same thing.
4. The tool definitions and the conversation history, which are sent again with every model call.
5. 0.97¹² ≈ 0.69.
6. It used the workflow where a procedure exists (perfect and cheap) and the agent only for the request type with no procedure.

</details>

## Interview questions

1. **When would you not use an agent?** When the prompt can answer the request, or when the steps can be written down in advance: a single call or a workflow is cheaper, faster, more reliable and easier to test.
2. **Workflow or agent for a customer-support bot?** Usually a hybrid: route frequent request types to workflows with code-enforced policies, send the rest to an agent with limits and approval for side effects, and escalate what fails.
3. **Why do long-horizon agents fail?** Errors compound: success is roughly per-step reliability to the power of the number of steps, so small per-step error rates destroy long tasks. Mitigations: fewer steps (better tools), verification, checkpoints and recovery.
4. **How do you estimate whether an agent is affordable?** Measure tokens and calls per task on a representative set, multiply by price and volume, and compare with the value of the extra tasks it solves.
5. **What is the autonomy spectrum?** One call, augmented call, workflow, agent, multi-agent: each step right adds flexibility and costs predictability, money and latency.
