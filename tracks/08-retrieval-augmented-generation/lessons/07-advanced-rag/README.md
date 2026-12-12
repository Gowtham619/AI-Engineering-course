# 8.7 Advanced RAG patterns

**Time:** about 3 hours. **Prerequisites:** 8.1 to 8.6. **Needs:** nothing beyond the base install.

**After this lesson you can:**

- Implement parent-child (small-to-big) retrieval and compare it at an equal context budget
- Extract a knowledge graph of relations and use it for multi-hop questions (the idea behind GraphRAG)
- Extract structured records from documents and answer aggregate questions that passage retrieval cannot
- Recognise which question types need which pattern, and where each one breaks

## Why it matters

Plain RAG retrieves a few passages and hopes they contain the answer. Three kinds of question break that hope:

- **Questions that need more context than the matching passage**: the sentence that matches is small, the context that explains it is large.
- **Questions about relations**: "the product that uses the same charger as X" needs a link that no single passage completes.
- **Questions about the whole collection**: "which product is the heaviest?" or "how many are IP68?" need every document, not the top five.

Each has a well-known pattern. Each also adds indexing work and new ways to fail, so use them where the evaluation (lesson 8.6) shows the failure, not by default.

## Concept

| Pattern | Index | Query | Fixes | Costs |
|---|---|---|---|---|
| **Parent-child** | Small chunks for matching, linked to larger parents | Match children, return parents | Precise matching with complete context | More tokens per hit; two-level index |
| **Knowledge graph** | Entities and relations extracted from documents | Resolve relations in the graph, then retrieve | Multi-hop and relationship questions | An extraction call per document; graph maintenance |
| **GraphRAG (community summaries)** | The graph's clusters summarised by a model | Answer from summaries | "What are the main themes?" questions | Large indexing cost; summaries go stale |
| **Structured extraction** | Records with a schema (one row per product) | A query (SQL, pandas) over the records | Aggregates, filters, rankings, counts | A schema; extraction errors propagate silently |
| **Multimodal** | Page images or figures embedded or described | Retrieve images; a vision model reads them | Charts, diagrams, scanned tables | Cost; harder evaluation |

## Build it from scratch

[advanced.py](advanced.py) implements the first, second and fourth patterns on the lesson 8.4 index. Extraction would be a model call per document in production; here regular expressions do it, which works perfectly on generated documents and would not on real ones (see the solutions for how to measure extraction).

```bash
uv run python tracks/08-retrieval-augmented-generation/lessons/07-advanced-rag/advanced.py
```

### 1. Parent-child retrieval

```python
class ParentChildRetriever:
    def search(self, query, k):
        out = []
        for child in self.children.search(query, 4 * k):      # match sentences
            parent = self.parents[child.metadata["parent"]]    # return the section or guide they belong to
            if parent not in out:
                out.append(parent)
            if len(out) == k:
                break
        return out
```

```
   retriever                      k  recall  correct  tokens
   sections                       3    0.86     0.79      98
   sentences                      3    0.77     0.61      42
   sentences                      8    0.88     0.73     110
   sentences -> sections          3    0.82     0.75      94
   sections                       8    0.88     0.78     246
   sections                      13    0.89     0.83     399
   sentences -> whole guides      1    0.82     0.74     240
   sentences -> whole guides      2    0.95     0.92     400
```

- **Sentences to sections** does not beat sections (0.75 against 0.79 at the same budget). The sections here are already small, about 33 tokens; returning a section for a matched sentence adds little that the section index did not already have. Parent-child pays when parents are much larger than what you would index directly.
- **Sentences to whole guides**, at k=2 and 400 tokens, beats 13 sections at the same budget: 0.92 against 0.83. The gain is almost all on multi-hop questions (0.20 to 0.67). The charger relation is stated in *both* guides ("It uses the same charger as the Atlas tablet" appears in the partner's guide too), so the second guide retrieved is often the partner's, and returning the whole guide brings its warranty along. Thirteen separate sections never assemble that.
- At k=1, whole guides lose (0.74): one wrong guide and the answer is gone.

### 2. A knowledge graph

Extract relations once, at indexing time:

```
   30 products, 15 'shares charger with' edges, e.g. Atlas tablet -> ['Quill phone']
   baseline k=3:      partner's section found 0.00, correct 0.17, 1 retrieval
   graph, then k=3:   partner's section found 1.00, correct 1.00, 1 retrieval
```

The graph turns "the product that uses the same charger as the Atlas tablet" into "the Quill phone" with a lookup, then retrieves once. Compared with iterative retrieval (lesson 8.4), which reached the same recall with two retrievals and two model calls per question, the graph moves the work to indexing time. It answers only the relations you extracted, though: a question about a relation not in the graph falls back to plain retrieval. From the solutions, an extractor that misses edges loses accuracy one for one:

```
graph with 0% of edges missing: multi-hop correct 1.00
graph with 20% of edges missing: multi-hop correct 0.80
graph with 50% of edges missing: multi-hop correct 0.60
```

**GraphRAG**, as published by Microsoft, goes further: it clusters the extracted graph into communities and has a model summarise each, so questions about themes across a whole corpus ("what are the main complaints?") can be answered from summaries. It is expensive to build and worth it for that question type, not for fact lookup.

### 3. Structured extraction for aggregate questions

Extract one record per product (kind, weight, price, water resistance, battery, warranty), then answer with a query over the records:

```
   extracted table: 30 rows, 30 with every field
   16 questions, e.g. 'which camera is the heaviest' -> 'Umbra camera'
                                         within one kind  across all products             counting
   RAG, k=5                                        10/12                  0/2                  0/2
   RAG, k=20                                       12/12                  1/2                  1/2
   query over the extracted table                  12/12                  2/2                  2/2
```

The RAG reader here is a generous stand-in that reasons perfectly over the passages it sees; its only handicap is seeing k passages. That is enough to fail: "which product is the heaviest of all" needs all 30 weights, and counting needs every rating. Within one kind there are only five products, so k=20 happens to cover them. The pattern in production: route aggregate questions to a structured store (a SQL table built by extraction, or an existing database: lesson 8.8 calls it as a tool) and keep RAG for questions answered by passages.

## In production

- **Parent-child**: LangChain's `ParentDocumentRetriever` and LlamaIndex's auto-merging retriever implement it; choose parent size by the budget you can afford per hit.
- **Graphs**: extract triples with a model and a fixed relation schema; store in a graph database or a table of edges; validate on a labelled sample; re-extract when documents change.
- **Structured extraction**: a schema with types, extraction with structured output (lesson 6.4), validation (ranges, required fields), and an accuracy check against a labelled sample before anyone trusts an aggregate.
- **Text-to-SQL** over existing databases is often better than extraction: the data is already structured; RAG only needs to find the right table.
- **Multimodal**: embed page images (for example ColPali-style models) or caption figures at ingestion; send retrieved page images to a vision model.

## Pitfalls

- **Adding patterns without an evaluation** that shows the failure they fix.
- **Parent-child with parents barely larger than children.**
- **Comparing at different context budgets** (whole guides look great until you count their tokens).
- **Graphs with unmeasured extraction recall**: missing edges fail silently.
- **Aggregates from top-k passages**: confident, plausible, and wrong.
- **Extracted tables nobody validates.**

## Exercises

See [exercises.md](exercises.md). Solutions: [advanced_solutions.py](advanced_solutions.py).

## Quiz

1. When does parent-child retrieval help, and why did sentences-to-sections not help here?
2. Why did whole-guide parents help multi-hop questions?
3. How does a knowledge graph differ from iterative retrieval in where the work happens?
4. What happens to graph-based answers when extraction misses edges?
5. Why can top-k retrieval not answer "which product is the heaviest of all"?
6. What must you check before trusting answers from an extracted table?

<details>
<summary>Answers</summary>

1. When parents are much larger than what you would index directly; here sections were already small.
2. The relation is stated in both guides, so the partner's guide is often retrieved, and the whole guide brings the partner's fact along.
3. The graph does relation-finding at indexing time (one lookup per query); iterative retrieval does it at query time with extra retrievals and calls.
4. Those questions lose their answer, roughly one for one; the failure is silent.
5. It needs all 30 weights, and k passages cover only some products.
6. Extraction accuracy per field against a labelled sample, plus validation of ranges and missing values.

</details>

## Interview questions

1. **What is parent-child retrieval?** Index small chunks for precise matching, return their larger parents for context; size parents to the budget.
2. **When would you use a knowledge graph with RAG?** For relationship and multi-hop questions over entities with stable relations; extract with a schema; measure extraction.
3. **What is GraphRAG and what is it good for?** Graph extraction plus community summaries; good for global, thematic questions across a corpus; expensive to build and refresh.
4. **How do you answer "how many contracts expire this quarter?" with documents?** Extract structured fields into a table (or use the existing database) and query it; RAG over passages cannot count.
5. **How do you handle tables and charts in PDFs?** Keep tables as rows or extract them to records; for charts and scans, use page images with a vision model or captions at ingestion.
6. **How do you decide which advanced pattern to add?** From evaluation by question type: find which type fails and why, then apply the pattern that targets that failure, and re-measure at equal cost.
