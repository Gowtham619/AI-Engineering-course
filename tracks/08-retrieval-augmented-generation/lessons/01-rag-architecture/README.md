# 8.1 RAG architecture

**Time:** about 2 hours. **Prerequisites:** Tracks 6 and 7. **Needs:** nothing beyond the base install.

**After this lesson you can:**

- Draw the RAG pipeline and say what each stage is responsible for
- Build a minimal RAG system end to end and measure it
- Tell a retrieval failure from a generation failure
- Decide between RAG, fine-tuning and a long context

## Why it matters

A model knows what was in its training data, up to its cutoff date, and nothing about your company's documents, this week's prices, or a customer's account. **Retrieval-augmented generation** (RAG) closes that gap: find the relevant text at question time and put it in the prompt, so the model answers from it. It is the most common architecture for putting language models to work on private or changing knowledge: support assistants, documentation search, internal knowledge bases, contract and policy questions.

It is also two systems in one, and teams that treat it as one cannot fix it. When a RAG system gives a wrong answer, the cause is almost always one of two: the right text was not retrieved, or it was retrieved and the model did not use it correctly. This lesson builds the pipeline, then measures which of the two is failing.

## Concept

### The pipeline

```
offline:  documents ─► ingest ─► chunk ─► embed and index
online:   question ─► retrieve top k chunks ─► build the prompt ─► generate an answer with citations
```

- **Ingest** (lesson 8.2): turn PDFs, web pages and other formats into clean text with metadata.
- **Chunk** (lesson 8.3): split documents into pieces small enough to retrieve precisely and large enough to answer from.
- **Index** (Track 7): BM25, embeddings, or both.
- **Retrieve** (Track 7, lesson 8.4): the top k chunks for the question, possibly after rewriting it.
- **Augment**: put the chunks in the prompt, numbered, with instructions (lesson 8.5).
- **Generate**: the model answers from the sources, cites them, and says when they do not contain the answer.

### When to use RAG, fine-tuning or a long context

| Need | Best fit | Why |
|---|---|---|
| Facts that change, or that must be cited | **RAG** | Update a document and the next answer uses it; sources are visible |
| A style, format or narrow skill | **Fine-tuning** (lesson 5.8) | Behaviour is learned from examples |
| A small, fixed set of documents | **Long context** | Put everything in the prompt and cache it (lesson 6.5) |
| Access control per user | **RAG** | Retrieve only what this user may see (lesson 8.9) |

These combine. A fine-tuned model can answer from retrieved text; a long-context model can read many retrieved chunks. Fine-tuning does not reliably teach facts (lesson 5.8), and a long context is expensive per question and does not scale to large collections.

## Build it from scratch

The pieces are in the shared package, [src/aicourse/rag.py](../../../../src/aicourse/rag.py), because every lesson in this track reuses them: a `Chunk`, a section chunker, a hybrid `Retriever` (Track 7's weighted BM25 and embeddings), the `answer` step and `evaluate_rag`.

### The documents and questions

[src/aicourse/docset.py](../../../../src/aicourse/docset.py) generates user guides for 30 products: a specification table and sections on battery, warranty, reset and compatibility, all with concrete facts. Compatibility sections link pairs of products that share a charger. The 142 questions come in four kinds:

| Kind | Example | Needs |
|---|---|---|
| single (90) | "how long is the warranty on the Atlas tablet" | one section |
| multi (30) | "what is the warranty of the product that uses the same charger as the Cobalt phone" | two sections from two guides |
| compare (10) | "which is heavier, the Terra watch or the Quill earbuds" | two specification tables |
| unanswerable (12) | "what colours is the Ember earbuds available in" | nothing: the right answer is "I don't know" |

### The reader

The model is [src/aicourse/reader.py](../../../../src/aicourse/reader.py)'s `SimReader`, a simulated model with documented rules (it can be distracted by facts about the wrong product, overlooks passages in the middle of long contexts, chains two facts only sometimes, and invents answers unless told to refuse). **Its answers come from those rules, so the answer-accuracy numbers in this track show the shape of each effect, not a real model's size.** The retrieval numbers are real measurements and do not depend on it. Set `AICOURSE_LLM=claude` to run the same pipelines with a real model, at real cost.

### The pipeline

[rag_basics.py](rag_basics.py):

```python
chunks = [c for g in docset.guides.values() for c in section_chunks(g.id, g.markdown())]
retriever = Retriever(chunks)
used = retriever.search(question, k)
prompt = rag_prompt(question, [(c.label, c.text) for c in used], INSTRUCTIONS)
reply = llm.complete([{"role": "user", "content": prompt}]).text
```

```bash
uv run python tracks/08-retrieval-augmented-generation/lessons/01-rag-architecture/rag_basics.py
```

```
pipeline                    all  single  multi  compare  unanswerable  recall  prompt tokens
closed book                0.08    0.00   0.00     0.10          0.92     nan              0
RAG, top 1                 0.44    0.57   0.03     0.00          0.92    0.50             27
RAG, top 3                 0.63    0.80   0.17     0.00          1.00    0.67             80
RAG, top 5                 0.66    0.87   0.17     0.00          0.92    0.72            136
RAG, top 10                0.71    0.94   0.17     0.00          0.92    0.81            276
RAG, top 20                0.78    1.00   0.20     0.30          1.00    0.86            557
perfect retrieval          0.92    1.00   0.67     1.00          0.92
```

"Recall" is the share of supporting sections that were retrieved; "perfect retrieval" hands the reader exactly those sections.

- **Closed book**, the model answering alone, gets single-fact questions right 0% of the time. Its 0.92 on unanswerable questions comes from the instruction to say "I don't know", which it also says for everything else.
- **RAG with 5 chunks** answers 87% of single-fact questions.
- **More chunks raise recall and cost**: from 27 to 557 tokens of context per question. Recall at 20 chunks is still only 0.86.
- **Multi-hop and comparison questions barely work** with any k: they need two specific sections retrieved together. With perfect retrieval the same reader gets 67% and 100%. For these questions the bottleneck is entirely retrieval, and lessons 8.4, 8.7 and 8.8 are about fixing it.

### Retrieval miss or reader error?

From the solutions, every question classified:

```
top  3: {'retrieval miss': 53, 'correct': 89}
top  5: {'retrieval miss': 47, 'correct': 94, 'reader error': 1}
top 10: {'retrieval miss': 35, 'correct': 101, 'reader error': 6}
```

Almost every failure is a retrieval failure. Raising k converts some of them into successes and a few into **reader errors**: more chunks bring in facts about other products and push sources into the middle of a long context. This breakdown is the first diagnostic to run on any RAG system, and it tells you which half to work on.

### Updating knowledge

```
the documentation changes: Atlas tablet warranty 12 -> 36 months
  before re-indexing: The warranty of the Atlas tablet is 12 months. [1]
  after re-indexing:  The warranty of the Atlas tablet is 36 months. [1]
```

Change the document, re-index it, and the next answer is right. A fine-tuned model would need retraining, and might still repeat the old value.

## In production

- **Measure retrieval separately from generation**, always. A retrieval test set (questions with their supporting passages) is cheaper to build and run than an answer test set, and it localizes failures.
- **Frameworks** such as LlamaIndex, LangChain and Haystack package these stages; managed services from cloud and model providers run them for you. All of them make the same decisions this track makes explicit: how to chunk, how many chunks, how to prompt.
- **Keep the pipeline observable**: log the question, the retrieved chunk IDs and scores, the prompt and the answer for every request (Track 10).
- **Start simple**: section-based chunks, hybrid retrieval, a good prompt, a test set. Add complexity only where the failure analysis points.

## Pitfalls

- **Judging the system by its answers alone**, without measuring retrieval.
- **Raising k to fix everything**: cost and distraction rise with it.
- **Fine-tuning to add knowledge.**
- **No refusal instruction**, so missing context becomes invented answers.
- **Forgetting to re-index** when documents change.
- **Testing only single-fact questions** and missing that multi-hop questions fail.

## Exercises

See [exercises.md](exercises.md). Solutions: [rag_basics_solutions.py](rag_basics_solutions.py).

## Quiz

1. What are the stages of a RAG pipeline?
2. Why did the closed-book model score 0.92 on unanswerable questions?
3. Why do multi-hop questions fail even with 20 chunks?
4. What did raising k from 5 to 10 do to the two kinds of failure?
5. When would you choose a long context over RAG?
6. Why is RAG better than fine-tuning for facts that change?

<details>
<summary>Answers</summary>

1. Ingest, chunk, index, retrieve, augment the prompt, generate.
2. The instruction tells it to say "I don't know" when the sources lack the answer; with no sources, it says that to nearly everything, which happens to be right for unanswerable questions.
3. Both supporting sections must be retrieved together, and the second (the partner product's) does not match the question's words well.
4. Retrieval misses fell from 47 to 35; reader errors rose from 1 to 6, because more chunks bring distractors and push sources into the middle of the context.
5. When the document set is small and fixed enough to fit, especially with prompt caching.
6. Updating a document and re-indexing changes the next answer immediately and visibly; fine-tuning needs retraining and does not reliably store facts.

</details>

## Interview questions

1. **Walk through a RAG system's architecture.** Offline ingestion, chunking and indexing; online query processing, retrieval, prompt construction with numbered sources, generation with citations and refusal; logging and evaluation throughout.
2. **A RAG system gives wrong answers. How do you debug it?** Check whether the supporting passage was retrieved; if not, work on ingestion, chunking or retrieval; if it was, work on the prompt, the context order and size, or the model.
3. **RAG or fine-tuning for a support assistant over product manuals?** RAG for the facts, with citations and freshness; optionally fine-tuning for tone or format.
4. **How do you choose k?** Measure retrieval recall and answer accuracy against k on a test set; balance recall against cost, latency and distraction.
5. **Why do multi-hop questions break simple RAG?** One retrieval step rarely brings back all the needed passages; use query decomposition, iterative retrieval or graph structure.
6. **How do you keep a RAG system's knowledge current?** Re-index changed documents incrementally, track document versions, and test answers after updates.
