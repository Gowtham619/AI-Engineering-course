# P13 Agentic RAG

**Track:** 8. **Time:** 10-14 hours. **Prerequisites:** P12, lessons 8.4, 8.7, 8.8, 6.4. **Needs:** nothing beyond the base install.

## What you build

An agent on top of your P12 system: retrieval exposed as a tool, with a product list and a structured product table as further tools, in a loop that routes, retrieves iteratively and corrects itself. Then the evidence, in P12's own evaluation, that it beats P12 where single-shot RAG fails, and what that costs.

```
question -> [agent] -> search_docs -> [agent] -> search_docs (second hop) -> [agent] -> answer -> P12's guard
                    \-> list_products (misspelled product)  /
                    \-> query_products (aggregates) -------/
```

```
$ python p13_agent.py ask "what is the price of the product that uses the same charger as the Vela speaker"
The price of the Terra watch is $286. [1]
  2 tool calls, 3 model calls; sources: ['Vela speaker user guide > Compatibility', ..., 'Terra watch user guide > Specifications', ...]
```

The headline requirement: **P13 beats P12 on multi-hop questions with a paired significance test (p < 0.05) on the same test questions, without getting worse on single-fact or unanswerable questions**, and you report tool and model calls per question.

## The data

The same as P12: `aicourse.docset`'s 30 guides in three formats and P12's test half of the 142 questions. Add two question types P12 was never built for: single-fact questions with a misspelled product ("Nvoa phone") and aggregate questions ("which product is the heaviest of all", "how many products have a water resistance of IP68").

The agent's decisions come from a rule-based policy you write (a `ToolModel`), so the evaluation is offline, free and repeatable; `aicourse.tooluse.ClaudeToolModel` runs the same loop and tools with a real model (costs money; ask first). State clearly in your README which numbers come from which.

## Requirements

### Tools

1. `search_docs(query)` over your P12 index, returning a few labelled passages and recording what was retrieved.
2. `list_products()` and `query_products(field, kind)`, the table **extracted from the parsed documents** (not from `docset` facts), with an extraction accuracy check.
3. Tool descriptions written for the model: what each does and when to use it.

### The agent

4. Routing (aggregates to the table), iterative retrieval (a second hop when results reveal the product the question is about), comparisons (a search per product), self-correction (misspelled products via the product list).
5. Limits: maximum steps and searches; a graceful answer when a limit is hit.
6. Context pruning before the final answer (lesson 8.8 showed why).
7. P12's groundedness guard on every answer.

### Evaluation

8. P12 and P13 on the same questions, accuracy by kind, a paired sign test per kind, tool calls and model calls per question.
9. A search-budget sweep (1 to 4 searches): accuracy against calls.
10. Faithfulness of P13's answers and how often the step limit was hit.

### Tests

11. Offline: table extraction against the facts, a two-search multi-hop trajectory, typo correction, aggregates, refusal, and the headline comparison.

## Getting started

Copy [starter/p13_agent_starter.py](starter/p13_agent_starter.py) next to your `p12_docqa.py` as `p13_agent.py`.

Suggested order:

1. The three tools, tested on their own.
2. An agent that only searches once and answers: it should match P12. If it does not, find out why before going further.
3. The second hop for multi-hop questions; check trajectories, not just answers.
4. Comparisons, typos and aggregates, one at a time, each measured.
5. Pruning, limits and the guard; then the full comparison and the budget sweep.

Questions to answer in your README:

- Where does P13 gain, where is it equal, and is it worse anywhere? Why?
- What do the extra calls cost per question and per month at your assumed price (lesson 8.9)?
- How would you route easy questions around the agent, and what would that save?
- If you ran a real model (with agreement), how did its trajectories differ from your policy's?

## Done when

- Multi-hop accuracy beats P12 with p < 0.05 on the same test questions.
- Single-fact and unanswerable accuracy are no worse than P12's.
- Tool and model calls per question are reported per kind.
- Tests pass offline.

## Rubric

| Area | Meets the bar | Exceeds it |
|---|---|---|
| Tools | Three tools, clear descriptions, extracted table | Extraction accuracy measured; tool errors returned as results |
| Agent | Hops, comparisons, self-correction, limits | A grading step that rewrites failed searches (corrective RAG) |
| Evaluation | Same questions as P12, paired tests, call counts | Trajectory evaluation; budget sweep; cost per month |
| Cost control | Limits and pruning | Routing easy questions around the agent, measured |
| Honesty | Separates the policy's numbers from a model's | Real-model comparison on a sample, with agreement |

## Stretch goals

- **A real model.** With the user's agreement to the cost, run 30 questions with `ClaudeToolModel` and compare accuracy, calls and trajectories.
- **LangGraph.** Rebuild the loop as a LangGraph graph with explicit retrieve, grade, rewrite and answer nodes (Track 11).
- **A router.** Send questions to P12 when one search clearly answers them, to the agent otherwise; report the savings.
- **A third relation.** Add accessory compatibility and three-hop questions.

## Reference solution

[solution/p13_agent.py](solution/p13_agent.py), tested by [solution/test_p13_agent.py](solution/test_p13_agent.py). It imports the P12 reference solution. Open it after yours meets the bar.

```
P12 vs P13 on 91 questions (P12's test half plus misspelled and aggregate questions)

  kind             n    P12    P13       p  tool calls  model calls
  single          38   1.00   1.00  1.0000        1.00         2.00
  multi           12   0.33   1.00  0.0078        2.00         3.00
  compare          5   0.80   1.00  1.0000        1.20         2.20
  unanswerable     6   1.00   1.00  1.0000        1.00         2.00
  typo            20   0.00   0.95  0.0000        3.00         4.00
  aggregate       10   0.00   1.00  0.0020        1.00         2.00
  all             91   0.57   0.99  0.0000        1.58         2.58

  P13 faithfulness 1.000; step limit hit 0 times

  multi-hop: P12 0.33 -> P13 1.00, p = 0.0078, beats P12
```

The comparison gain (0.80 to 1.00) is one question of five, not significant. Every single-fact question now costs two model calls instead of one, the main argument for routing easy questions around the agent. Multi-hop accuracy of 1.00 is the simulator answering a resolved question perfectly; a real model would not. The reference skips the budget sweep; yours should include it.
