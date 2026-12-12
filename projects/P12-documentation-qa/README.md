# P12 Documentation Q&A with RAG

**Track:** 8. **Time:** 12-16 hours. **Prerequisites:** lessons 8.1 to 8.6, P11. **Needs:** nothing beyond the base install.

## What you build

A question-answering system over a product documentation set, from the raw files to cited answers, and the evaluation that proves it meets a bar:

```
raw files (Markdown, HTML, PDF text) -> parse -> chunk -> hybrid index
question -> retrieve -> order -> grounded prompt -> answer -> verify citations -> groundedness guard -> answer + sources
```

```
$ python p12_docqa.py ask "how much does the Atlas tablet weigh"
The weight of the Atlas tablet is 173 g. [1]
  [1] Atlas tablet user guide > Specifications (markdown, updated 2026-07-27)
  [2] Atlas tablet user guide > Warranty (markdown, updated 2026-07-27)
  ...
```

The headline requirement: **the system meets every threshold below on held-out questions**, and you can show how each design choice moved the numbers.

| Metric | Threshold |
|---|---|
| Retrieval recall, answerable single-document questions (single-fact and comparison) | ≥ 0.90 |
| Faithfulness (answers supported by the retrieved sources, or refusals) | ≥ 0.95 |
| Citation validity (every cited source supports the answer) | ≥ 0.95 |
| Single-fact correctness | ≥ 0.95 |
| Unanswerable correctness (refuses) | ≥ 0.85 |

Multi-hop questions are reported but have no threshold: single-shot RAG cannot do them well, and P13 exists to fix that.

## The data

`aicourse.docset`: 30 product guides, 10 each published as clean Markdown, as HTML with navigation, a cookie banner and a footer, and as text extracted from a PDF (running headers, page numbers, hyphenation, flattened tables). `docset.raw(guide_id)` returns the file as published; `docset.formats[guide_id]` says which format. 142 questions with reference answers and supporting sections: single-fact, multi-hop, comparison and unanswerable.

Answers come from `aicourse.reader.SimReader` (lesson 8.1), a rule-based reader that behaves like a model would with distractors, missing information and long contexts. Retrieval, parsing and checking are real; answer accuracy is the simulator's. Set `AICOURSE_LLM=claude` to run with a real model (costs money; ask first).

## Requirements

### Ingestion

1. Parse all three formats into documents with a title, sections and metadata (format, product, last-updated date). No boilerplate, page furniture or broken words may reach the index.
2. Keep tables usable: each fact must stay attached to its product (lesson 8.2).

### Indexing

3. A chunking strategy chosen by measurement (lesson 8.3), with contextual labels.
4. Hybrid retrieval (BM25 and embeddings, lesson 7.7) over the chunks.

### Answering

5. A grounded prompt: numbered, labelled sources; citations; refusal; scope to the product asked about.
6. Context ordering for long contexts (lesson 8.5).
7. Citation verification in code, with repair of wrong source numbers.
8. A groundedness guard: never return a claim no retrieved source supports.

### Evaluation

9. Split the questions into development and test halves; tune settings (k, fusion weight, anything else) on development questions only.
10. Report every metric in the table, plus multi-hop and comparison correctness, overall correctness with a 95% bootstrap interval, and exit non-zero if a threshold is missed (so it can gate CI).
11. An ablation: the effect of at least three design choices (for example parsing, table sentences, the guard), each measured on development questions.

### Tests

12. Offline tests: each parser on each format, chunk metadata, citation repair and refusal, the split, and the thresholds on test questions.

## Getting started

Copy [starter/p12_docqa_starter.py](starter/p12_docqa_starter.py) into your repository as `p12_docqa.py`.

Suggested order:

1. Markdown only, section chunks, hybrid retrieval, the grounded prompt. Evaluate. This is your baseline.
2. HTML and PDF parsing; check parsed output by reading it, then by measuring recall per format.
3. Table rows as sentences; measure specification questions before and after.
4. Citation verification and the groundedness guard; measure faithfulness and citation validity.
5. The dev/test split, tuning, the final report and the CI exit code.

Questions to answer in your README:

- Which change moved retrieval recall most, and on which formats?
- How often did the guard replace an answer, and how many of those were correct answers lost?
- Why does multi-hop correctness stay low whatever you tune?
- What would you change first to run this on 50,000 real documents?

## Done when

- `python p12_docqa.py eval` meets every threshold on test questions and exits 0.
- Settings were chosen on development questions only.
- The ablation shows at least three design choices with their measured effect.
- Tests pass offline.

## Rubric

| Area | Meets the bar | Exceeds it |
|---|---|---|
| Ingestion | Three formats, clean sections and metadata | Recall per format reported; a junk-rate check |
| Indexing | Measured chunking, hybrid retrieval | Contextual retrieval ablated; parent-child compared |
| Answering | Citations verified, guard in place | Evidence quotes shown; edges ordering ablated |
| Evaluation | Thresholds on a held-out half, interval | Per-kind intervals; failure diagnosis (lesson 8.6) |
| Engineering | CLI, CI exit code, tests | Incremental re-indexing by content hash (lesson 8.9) |
| Honesty | Separates real from simulated numbers | Runs a sample with a real model, with the user's agreement |

## Stretch goals

- **Real documentation.** With the user's agreement to the download, index a real open-source project's documentation, write 30 questions with answers, and report the same metrics.
- **A real model.** With the user's agreement to the cost, run the evaluation with `AICOURSE_LLM=claude` and compare with the simulator.
- **Freshness.** Change three guides, re-index incrementally, and show the answers change and nothing else is re-embedded.
- **An HTTP API** with the `ask` endpoint returning the answer, sources and checks as JSON.

## Reference solution

[solution/p12_docqa.py](solution/p12_docqa.py), tested by [solution/test_p12_docqa.py](solution/test_p12_docqa.py). Open it after yours meets the bar.

```
30 documents (10 html, 10 markdown, 10 pdf) -> 210 chunks; tuned on 81 dev questions: k=5, alpha=0.3
test set: 61 questions

  retrieval recall (answerable)    0.988  PASS (>= 0.90)
  retrieval recall (multi-hop)     0.500
  faithfulness                     1.000  PASS (>= 0.95)
  citation validity                1.000  PASS (>= 0.95)
  single-fact correctness          1.000  PASS (>= 0.95)
  multi-hop correctness            0.333
  comparison correctness           0.800
  unanswerable correctness         1.000  PASS (>= 0.85)
  overall correctness              0.852

  overall correctness 95% interval: [0.754, 0.934]

all thresholds met
```

With 61 test questions the interval is about 18 points wide: enough to check thresholds, not to separate small improvements (lesson 8.6). The reference skips the ablation report; yours should include it.
