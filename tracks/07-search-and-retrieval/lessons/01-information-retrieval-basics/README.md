# 7.1 Information retrieval basics

**Time:** about 3 hours. **Prerequisites:** 2.9, 3.9. **Needs:** nothing beyond the base install.

**After this lesson you can:**

- Describe a search problem as documents, queries and relevance judgements
- Compute precision, recall, MRR, MAP and nDCG, and say what each rewards
- Compare two search systems and tell a real difference from noise
- Recognise when relevance judgements are biased towards one system

## Why it matters

Search sits inside almost every AI system you will build. Retrieval-augmented generation (Track 8) is search followed by a model call, and the model can only be as good as what search hands it: lesson 6.5 measured that, if the answer is not in the context, no prompt can recover it. Agents search tools, memories and documents. Recommendations are search without a typed query.

Every decision in this track (which tokenizer, which embedding model, how to combine, whether to rerank) is a decision about a number, and this lesson defines the numbers. It also covers the two ways those numbers most often mislead: averages that hide whole classes of query, and judgements that favour the system they were collected from.

## Concept

### The pieces

- **Documents**: the things you search. A help article, a product, a code file, a passage of a longer text.
- **Queries**: what users type, or what a model generates.
- **Relevance judgements** ("qrels"): for each query, which documents are relevant, often graded: 2 for a full answer, 1 for partially useful, 0 or absent for not relevant.
- **A run**: a system's ranked list of documents for each query.

Evaluation compares runs with qrels. Collecting qrels is the expensive part: someone has to decide what is relevant.

### The metrics

For one query, with the ranked list cut at `k`:

| Metric | Question it answers | Good for |
|---|---|---|
| **Precision@k** | What share of the top k is relevant? | Result pages people scan |
| **Recall@k** | What share of the relevant documents is in the top k? | RAG, where k documents go into the model |
| **MRR@k** | How high is the first relevant result (1/rank)? | Navigational search, one right answer |
| **MAP@k** | Precision averaged over the rank of every relevant result | Ranking all relevant documents well |
| **nDCG@k** | How close is the ranking to the ideal, using graded relevance and a discount by position? | General ranking quality; the usual headline metric |

Each is averaged over queries. **nDCG** deserves a closer look, because it is the usual headline number:

```
DCG@k  = sum over ranks i of (2^grade_i - 1) / log2(i + 1)
nDCG@k = DCG@k of the ranking / DCG@k of the best possible ranking
```

The gain `2^grade - 1` makes a full answer (grade 2, gain 3) worth three times a partial one (grade 1, gain 1). The discount `1 / log2(i + 1)` makes rank 1 count fully, rank 3 half, rank 7 a third. Dividing by the ideal puts every query on the same 0 to 1 scale.

### A worked example

One query; document d1 is a full answer (grade 2) and d4 is partial (grade 1). The ideal ranking puts d1 first and d4 second: `DCG = 3/log2(2) + 1/log2(3) = 3 + 0.631 = 3.631`.

| Ranking | DCG | nDCG@5 |
|---|---|---|
| d1, d4, d2, d3, d5 | 3.631 | 1.000 |
| d2, d1, d3, d4, d5 | 3/log2(3) + 1/log2(5) = 1.893 + 0.431 = 2.324 | 0.640 |
| d2, d3, d5, d4, d1 | 1/log2(5) + 3/log2(6) = 0.431 + 1.161 = 1.591 | 0.438 |

Moving the answer from rank 1 to rank 2 costs more than a third of the score.

### Which metric?

Choose by how the results are used:

- A person reads the first result: **MRR**.
- A person scans a page of ten: **nDCG@10** or **precision@10**.
- A model reads the top k: **recall@k**, because anything missing is unrecoverable, and the model, not the order, will sort out the rest. Track 8 uses recall@k for retrieval.

Metrics can disagree about which of two systems is better. Report the one that matches the use, and look at more than one.

### Comparing systems

Two systems are compared on the same queries, query by query, with a paired test (lessons 3.9 and 5.12). The usual one in retrieval is the **randomization test**: if the systems were equivalent, swapping their scores on any query would not matter, so swap at random many times and see how often the difference is as large as the one observed. Small differences on a few dozen queries are rarely significant.

### Judgements are incomplete

Nobody can judge every document for every query. Real test collections are built by **pooling**: run several systems, take the top results of each, and judge only those. Anything outside the pool is unjudged, and the metrics treat it as not relevant. That has two consequences:

- **A new system is penalized** for finding relevant documents that no pooled system found: they count as wrong.
- **Scores are inflated** when relevant documents are missing from the judgements, because the ideal ranking that nDCG divides by is built from the judged documents only.

Defences: pool from many diverse systems, pool deeply, and report the share of a system's top results that was ever judged. A low share means its score is not trustworthy.

## Build it from scratch

The metrics are in the shared package, [src/aicourse/ireval.py](../../../../src/aicourse/ireval.py), because every lesson in this track and the projects use them. Each is a few lines: `ndcg_at_k` is

```python
ideal = dcg(sorted(relevant.values(), reverse=True)[:k])
return dcg([relevant.get(d, 0) for d in ranked[:k]]) / ideal if ideal else 0.0
```

The module also reads and writes the TREC formats that standard tools use, so runs from this course can be checked with `trec_eval` or `ir_measures`.

### The benchmark

[src/aicourse/searchdata.py](../../../../src/aicourse/searchdata.py) generates the test collection for the whole track: a help centre for 60 products, 810 documents, and 1,800 queries with graded judgements. Each query has one answering article (grade 2) and three general pages on its topic (grade 1). The products are split into train, dev and test so that later lessons can train models on some products and test on others.

Every query is one of three types:

| Type | Example | The answering article says |
|---|---|---|
| keyword | "what is the battery life of the Lumen laptop" | "battery life" |
| paraphrase | "what is the runtime on a charge of the Lumen laptop" | "battery life" |
| code | "what is the battery life of the LU-7064" | "Lumen laptop (LU-7064)" |

The paraphrase queries carry the central problem of search: the right document uses different words.

### Results

[ir_basics.py](ir_basics.py) compares four systems on the 720 test queries:

```bash
uv run python tracks/07-search-and-retrieval/lessons/01-information-retrieval-basics/ir_basics.py
```

```
system            nDCG@10  MRR@10  answer R@10   P@10
random              0.006   0.002        0.008  0.005
BM25                0.420   0.506        0.624  0.130
BM25 + synonyms     0.485   0.553        0.693  0.166
oracle              1.000   1.000        1.000  0.400
```

The random and oracle rows bracket what is possible. The oracle's precision@10 is 0.400 because each query has only four relevant documents. "BM25 + synonyms" is BM25 with a small hand-made thesaurus that maps every phrasing of a topic to one shared term.

### The average hides the story

```
nDCG@10 by query type:
  keyword     BM25 0.707  BM25 + synonyms 0.732
  paraphrase  BM25 0.113  BM25 + synonyms 0.198
  code        BM25 0.441  BM25 + synonyms 0.525
```

BM25's 0.420 is the average of a system that is good at keyword queries and nearly useless on paraphrases. On paraphrase queries it finds the right *product* (its name is in the query) but cannot tell which of the product's ten articles answers the question. Every later lesson reports results by query type for this reason.

### Is the difference real?

```
BM25 + synonyms vs BM25: mean difference +0.065, randomization test p = 0.0002
the same comparison on 20 random queries: p = 0.026
```

With 720 queries the improvement is unambiguous; with 20 it is borderline, and a different 20 could easily have shown nothing. The solutions add bootstrap intervals: BM25 is 0.420 [0.398, 0.442] and BM25 with synonyms 0.485 [0.464, 0.506].

### Judgements pooled from one system

Suppose the judgements had been collected only from BM25's top 10:

```
  BM25             true nDCG@10 0.420, with pooled judgements 0.675, top 10 judged 100%
  BM25 + synonyms  true nDCG@10 0.485, with pooled judgements 0.711, top 10 judged 83%
```

Both scores jump, because relevant documents missing from the pool also vanish from the ideal ranking nDCG divides by. And the gap between the systems shrinks from 0.065 to 0.036: the synonym system finds relevant documents BM25 did not, and the pool counts them as wrong. The "top 10 judged" column is the warning sign: 17% of the second system's results were never judged.

Deeper pools do not fully fix it. From the solutions:

```
pool depth, measured gap, true gap:
    1  -0.001  +0.065
    3  +0.006  +0.065
   10  +0.036  +0.065
   50  +0.082  +0.065
```

At depth 50 the measured gap overshoots the truth. The reason: BM25 never retrieves 40% of the relevant documents in its top 100 (mostly general pages that use a different phrasing), so no depth of a BM25-only pool contains them. A pool cannot contain what none of its systems found. This is why real collections pool from many different systems.

### Metrics disagree

Nine BM25 settings (k1 and b varied), ranked by each metric, compared with the ranking by nDCG@10 (Kendall tau, 1 meaning identical order):

```
{'mrr@10': 0.056, 'p@10': 0.944, 'map@10': 0.889}
```

Choosing BM25's settings by MRR would pick differently from choosing by nDCG. MRR looks only at the first answer; nDCG at all four relevant documents. Decide which matters before tuning.

## In production

- **Build a judged query set early**: a few hundred real queries with judgements from people who know the domain. It is the most valuable asset in a search project.
- **Use a model to draft judgements**, then have people check a sample (lesson 5.12). Calibrate the model against the people before trusting it.
- **Report by query type or segment**: navigational, informational, rare terms, long queries, and whatever distinguishes your users.
- **Online metrics** complement offline ones: click-through, time to first click, reformulation rate, "no results" rate. They measure real behaviour and are confounded by position: people click what is on top. Interleaving and A/B tests address that.
- **Standard tools**: `trec_eval`, `ir_measures`, and `ranx` compute every metric here from TREC-format files; public benchmarks such as BEIR and MS MARCO provide qrels.
- **Watch the judged fraction** whenever you evaluate a new kind of system on old judgements.

## Pitfalls

- **One average** over very different kinds of query.
- **A metric that does not match the use**: precision for a RAG pipeline, recall for a single-answer box.
- **Small query sets**, and differences declared from them.
- **Evaluating a new system on judgements pooled from the old one.**
- **Tuning on the test queries.**
- **Comparing numbers across collections or cutoffs**: nDCG@10 on one benchmark says nothing about nDCG@10 on another.

## Exercises

See [exercises.md](exercises.md). Solutions: [ir_basics_solutions.py](ir_basics_solutions.py).

## Quiz

1. What are qrels?
2. Which metric would you use for the retrieval step of a RAG system, and why?
3. In nDCG, why `2^grade - 1`, and why divide by the ideal DCG?
4. BM25 scores 0.707 on keyword queries and 0.113 on paraphrases. What does that say about its 0.420 average?
5. What is pooling, and how does it bias evaluation?
6. Why did deeper pooling not remove the bias here?

<details>
<summary>Answers</summary>

1. Relevance judgements: for each query, which documents are relevant and how much.
2. Recall at the number of passages you send, because a missing passage cannot be recovered, while the model can cope with order.
3. The exponential gain makes highly relevant documents count much more than partially relevant ones; dividing by the ideal puts every query on a 0 to 1 scale.
4. It averages two very different behaviours and describes neither.
5. Judging only the top results of some systems; documents outside the pool count as not relevant, which penalizes systems that find different relevant documents and inflates scores.
6. Relevant documents BM25 never retrieves cannot enter a BM25-only pool at any depth.

</details>

## Interview questions

1. **Explain nDCG.** Graded gains discounted by log of rank, summed, divided by the best possible value; 1 is a perfect ranking.
2. **How would you evaluate a new search system for your product?** A set of real queries with graded judgements, metrics matched to the use, paired comparison with the current system, per-segment results, and an online test.
3. **When is MRR the right metric, and when is it misleading?** When one answer matters and users read the first result; misleading when several results matter, as with RAG.
4. **What is the danger of evaluating a new retriever on an old benchmark's judgements?** Unjudged relevant documents it finds count as wrong; check the judged fraction and add judgements.
5. **How many queries do you need?** Enough for the difference you care about to exceed the noise; compute an interval or run a randomization test, typically hundreds.
6. **Offline metrics improved but online engagement did not. Why?** The query set or judgements do not represent real traffic, the metric does not match user goals, or the change helps queries users rarely send.
