# Exercises: 8.7 Advanced RAG patterns

Solutions are in [advanced_solutions.py](advanced_solutions.py).

## 0. By hand

1. A guide has 7 sections of about 33 tokens. With a 400-token budget, how many sections fit, and how many whole guides?
2. Graph: A shares a charger with B; B works with accessory X; C works with X. Which products share an accessory with A's charger partner?
3. Which pattern would you use for each: (a) "what does error E42 mean on the Nova phone?" (b) "which phones cost less than $300?" (c) "which accessory works with the product that shares a charger with the Atlas tablet?"

<details>
<summary>Answers</summary>

1. About 12 sections (400 / 33); about 1.7 guides (7 × 33 = 231 tokens each), so 1 whole guide fits, or 2 with a little over budget.
2. A's partner is B; B works with X; C also works with X: C.
3. (a) Plain RAG. (b) Structured extraction and a query (filter). (c) A knowledge graph (two relations), or iterative retrieval.

</details>

## 1. Check extraction

Write `extraction_accuracy(table, docset)` per field. Then make extraction realistic: add a 5% chance per field of a wrong value. What happens to the aggregate answers?

## 2. Missing edges

Write `drop_edges(graph, share)` and measure multi-hop accuracy as edges go missing. Add a fallback: when the graph has no edge, use iterative retrieval (lesson 8.4). How much accuracy does the fallback recover?

## 3. Parent size

Make parents of two, three and four consecutive sections. Plot accuracy against tokens per question for each, and for plain sections. Where is the best trade-off?

## 4. A second relation

Add "works with accessory" edges from the Compatibility sections and write questions that need it ("which products work with the same accessory as the X?"). Answer them with the graph.

## 5. Routing

Combine the three patterns with a router (lesson 8.4): aggregate questions to the table, relation questions to the graph, the rest to plain retrieval. Evaluate on all questions plus the aggregates.

## 6. Stretch: community summaries

Group products by charger family and accessory, write a template "summary" per group, and answer a thematic question ("what accessories are common across cameras?") from the summaries. With the user's agreement to the cost, write the summaries with a real model instead.
