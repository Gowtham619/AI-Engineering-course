# 8.6 RAG evaluation

**Time:** about 3 hours. **Prerequisites:** 8.1 to 8.5, 6.6 (evaluating LLM applications). **Needs:** nothing beyond the base install.

**After this lesson you can:**

- Build a RAG test set with reference answers and supporting passages
- Compute retrieval metrics (context recall, precision, MRR) and answer metrics (correctness, faithfulness, refusals)
- Put confidence intervals on results and know how many questions a comparison needs
- Judge whether a synthetic test set can stand in for real questions
- Gate changes in CI with thresholds per question type

## Why it matters

Every lesson so far changed something (parsing, chunking, query rewriting, prompts) and measured the effect. That is the habit that separates a RAG system that improves from one that drifts: without a test set, a new prompt that fixes the complaint in front of you can quietly break refusals, and nobody notices until users do. RAG has two stages that fail differently, so it needs metrics for each, and it needs to know when a difference is real.

## Concept

### The test set

Each item: a question, a reference answer (or "unanswerable"), and the supporting passages. Cover the question types users ask (single facts, comparisons, multi-hop, unanswerable, follow-ups) in roughly the proportions they occur, plus the hard cases that matter most. Start with 50 to 100 written by people who know the documents; grow it from production logs and every bug report.

### Metrics

| Stage | Metric | Question it answers |
|---|---|---|
| Retrieval | **Context recall** | Were the supporting passages retrieved? |
| Retrieval | **Context precision** | How much of the context is useful? |
| Retrieval | **MRR** | How high was the first supporting passage? |
| Answer | **Correctness** | Does the answer match the reference? |
| Answer | **Faithfulness** | Is the answer supported by the retrieved context? |
| Answer | **Refusal rate** | How often does it say it doesn't know, and on which questions? |
| Answer | **Citation rate and validity** | Does it cite, and do the citations hold up? (lesson 8.5) |

Correctness needs reference answers; faithfulness does not, which is why it can also run on live traffic. Frameworks such as RAGAS, TruLens and DeepEval compute these with LLM judges; the definitions are the same.

### Uncertainty

142 questions give an accuracy with an interval about ±7 points wide. Compare systems **paired**, on the same questions, which removes the variation between questions (lesson 6.6).

## Build it from scratch

[rag_eval.py](rag_eval.py) keeps one `Record` per question (question, gold answer, support, retrieved chunks, reply), so any metric can be computed afterwards without rerunning anything.

```bash
uv run python tracks/08-retrieval-augmented-generation/lessons/06-rag-evaluation/rag_eval.py
```

### 1. The suite, by question kind

```
   kind             context recall context precision               MRR       correctness      faithfulness          refusals             cited
   all                        0.88              0.21              0.87              0.82              0.98              0.12              1.00
   single                     1.00              0.20              0.84              1.00              0.97              0.00              1.00
   multi                      0.50              0.20              0.95              0.17              1.00              0.13              1.00
   compare                    0.95              0.38              0.88              0.90              1.00              0.10              1.00
   unanswerable                nan               nan               nan              1.00              1.00              1.00               nan
```

Read it by row, not by the "all" line. The overall 0.82 hides a pipeline that is perfect on single facts and nearly useless on multi-hop questions, and the multi-hop row says why: half the support is never retrieved (recall 0.50), while faithfulness is 1.00, so the answers are confidently grounded in the wrong passages. Context precision of 0.20 at k=5 is expected with one supporting section: four of five chunks are noise the model must ignore. (Answer columns are the simulated reader's.)

### 2. Uncertainty

```
   k=1: 0.549  [0.472, 0.634]  (n=142)
   k=3: 0.789  [0.725, 0.852]  (n=142)
   k=5: 0.817  [0.754, 0.880]  (n=142)
   k=5 better than k=3? paired bootstrap p = 0.016
   the same comparison on 29 questions: 0.793 vs 0.793, p = 1.000
```

The intervals for k=3 and k=5 overlap almost entirely, yet the paired test finds k=5 better: the same questions are compared, and k=5 fixes four without breaking any. On a 29-question subset the difference vanishes. From the solutions, the chance that a random test set of n questions detects this 3-point gain:

```
  n=25   0.02
  n=50   0.10
  n=100  0.44
```

Small differences need hundreds of questions. With 50, you can detect large effects only, so do not tune on noise.

### 3. A synthetic test set

Generating questions from the documents with a model is a cheap way to get hundreds. The stand-in turns each fact sentence into a question, copying its wording as model-written questions tend to:

```
   180 synthetic questions, e.g. 'The weight of the Atlas tablet is how many grams' -> '173 g'
   60 name no product, e.g. 'Charging from empty takes how many minutes with the QuickVolt 20 Gen 13 charger': ambiguous or about no product
   retriever               real MRR  synthetic MRR  filtered
   BM25 only                  0.867          0.808     1.000
   hybrid                     0.840          0.789     1.000
   embeddings only            0.812          0.711     0.985
```

Two lessons. First, a third of the raw synthetic questions are unanswerable as written: generated from a sentence that names only a charger shared by two products, or nothing at all. Filter generated questions (here, require a product name; in practice, a model or human check that the question is answerable on its own). Second, once filtered they are **too easy**: they copy the document's words, so every retriever scores near 1.0 and the set cannot tell them apart, while real questions, worded differently, separate them. Synthetic sets are useful for coverage and smoke tests; decisions need real questions.

### 4. A regression gate

```
   current prompt               overall correctness 0.82  PASS
   refusal instruction deleted  overall correctness 0.75  FAIL: unanswerable correctness 0.25 < 0.85
```

Deleting one sentence from the prompt drops overall correctness by only 7 points, an amount a busy reviewer might accept, while unanswerable accuracy collapses from 1.00 to 0.25. The gate holds thresholds **per question kind**, so a collapse in a small group is not averaged away, and it does not hold multi-hop questions to a bar this pipeline cannot reach (that is lesson 8.8's job).

### Diagnosis

From the solutions, why each question failed at k=5:

```
  multi         {'wrong answer, support missing': 21, 'correct': 5, 'refused, support missing': 4}
  compare       {'refused, support missing': 1, 'correct': 9}
```

Every failure is a retrieval failure. The fix is in retrieval (lessons 8.4, 8.8), not the prompt.

## In production

- **Version the test set** with the code, and run it on every change to prompts, models, chunking, embeddings or retrieval.
- **Gate per slice** (question type, source, customer segment) with thresholds set from the current system minus a tolerance.
- **LLM judges** for correctness and faithfulness when answers are free text; validate the judge against human labels on a sample (lesson 6.6), and fix its prompt and model version.
- **Online evaluation**: faithfulness and refusal rate on live traffic, user feedback, and sampled human review; add failures to the test set.
- **Trace everything** (lesson 6.9 and Track 9): the rewritten query, retrieved chunk ids, prompt, reply. A failure you cannot replay cannot be diagnosed.
- **Report intervals**, not just means.

## Pitfalls

- **Only an overall number.**
- **Test sets too small** for the differences you are deciding on.
- **Unpaired comparisons.**
- **Trusting synthetic questions** without filtering, or for decisions.
- **Faithfulness without correctness**: grounded answers to the wrong question pass.
- **Tuning on the test set** until it no longer predicts production; keep a held-out part.

## Exercises

See [exercises.md](exercises.md). Solutions: [rag_eval_solutions.py](rag_eval_solutions.py).

## Quiz

1. Which metrics need reference answers, and which can run on live traffic?
2. What does high faithfulness with low correctness tell you about multi-hop questions?
3. Why can overlapping confidence intervals coexist with a significant paired difference?
4. Roughly how many questions did a 3-point difference need to be detected half the time?
5. What two problems did the synthetic test set have?
6. Why does the gate use thresholds per question kind?

<details>
<summary>Answers</summary>

1. Correctness and context recall need references; faithfulness and refusal rate do not.
2. The answers are supported by what was retrieved, but what was retrieved was the wrong passage: a retrieval failure.
3. The paired test compares the same questions, removing the large variation between questions that widens each interval.
4. More than 100 (44% detection at 100).
5. A third of the questions were ambiguous or unanswerable as written; after filtering, they copied the documents' wording and were too easy to separate retrievers.
6. Averages hide collapses in small groups (unanswerable 1.00 to 0.25 cost only 7 points overall) and hold kinds the pipeline cannot handle against the rest.

</details>

## Interview questions

1. **How do you evaluate a RAG system?** A test set with references and supports across question types; retrieval metrics and answer metrics per type; paired comparisons with intervals; online monitoring.
2. **What is the difference between context recall and faithfulness?** Recall: the needed passages were retrieved. Faithfulness: the answer is supported by what was retrieved.
3. **How big should a RAG test set be?** Enough to detect the differences you decide on: 50 to 100 for large effects, hundreds for a few points; grow it from production.
4. **Would you use synthetic questions?** For coverage and smoke tests after filtering for answerability; not as the basis for decisions, since they copy document wording.
5. **How do you stop regressions?** A versioned test set in CI with per-slice thresholds and traces for replay.
6. **How would you validate an LLM judge?** Compare with human labels on a sample, measure agreement, fix prompt and model version, recheck when either changes.
