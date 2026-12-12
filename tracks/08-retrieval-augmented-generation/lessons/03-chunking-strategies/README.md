# 8.3 Chunking strategies

**Time:** about 3 hours. **Prerequisites:** 8.1, 8.2. **Needs:** nothing beyond the base install.

**After this lesson you can:**

- Implement fixed, recursive, structure-aware and semantic chunking
- Compare chunkers fairly, at an equal context budget
- Explain contextual retrieval and when it matters
- Choose chunk size and overlap from measurements rather than defaults

## Why it matters

Retrieval returns chunks, not documents. The chunk boundaries decide what can be found and what the model sees: a chunk that cuts a sentence in half loses the fact it contained; a chunk that spans five topics matches many questions weakly and none strongly; a section that no longer says which product it describes cannot be matched to a question about that product.

Every RAG framework ships a default chunker with a default size, and many projects never question it. This lesson shows how much the choice matters, and how to make the comparison without fooling yourself.

## Concept

### Strategies

| Strategy | How | Strength | Weakness |
|---|---|---|---|
| **Fixed size** | Every N characters or tokens | Simple, predictable | Cuts sentences, tables and sections |
| **Fixed with overlap** | Windows overlap by M characters | Fewer facts lost at boundaries | Repeated text costs tokens |
| **Recursive** | Split on paragraphs, then lines, then sentences, then words, until pieces fit; merge small neighbours | Respects natural boundaries | Sizes vary |
| **Structure-aware** | One chunk per section, heading or slide | Boundaries where the author put them | Sections vary widely in size; a section may not name its subject |
| **Semantic** | Split where consecutive sentences' embeddings stop being similar | Follows topic changes in long prose | Needs embeddings; small fragments without a minimum size |

### Contextual retrieval

A chunk out of context loses what made it findable. "| Weight | 173 g |" does not say which product it describes; "It lasts about 18 hours" does not say what "it" is. **Contextual retrieval** prepends context to each chunk before indexing: at least the document title and section heading, or, in the fuller version, a sentence written by a model that situates the chunk within its document. The context is indexed with the chunk, so matching works; the model can still be shown the chunk alone or with its label.

### Compare at an equal budget

The trap in chunking experiments: bigger chunks put more text in front of the model, so they look better even when they are not. Fix the **context budget** (tokens of retrieved text per question) and retrieve as many chunks as fit, rounding down. Then a chunker wins only by choosing better text, not by showing more of it.

### Measure answers, not only retrieval

Retrieval recall counts whether the supporting section was touched. A 35-token fragment can "contain" a section by including its heading and none of its facts. Measure answer accuracy too.

## Build it from scratch

[chunking.py](chunking.py) implements every strategy on the same text, each guide as `heading\nbody` sections, and records which sections each chunk overlaps so recall is exact whatever the boundaries. The recursive chunker:

```python
def split(start, end, level):
    if end - start <= size or level == len(separators):
        return [(start, end)]
    sep = separators[level]                       # "\n\n", then "\n", then ". ", then " "
    ...
```

then merges neighbours while they fit.

```bash
uv run python tracks/08-retrieval-augmented-generation/lessons/03-chunking-strategies/chunking.py
```

### At a 200-token budget

```
chunker                     chunks  tokens   k  recall    all  single  multi  compare
fixed 150 characters           196      35   5    0.88   0.51    0.64   0.07     0.00
fixed 300 characters           106      64   3    0.82   0.56    0.68   0.17     0.20
fixed 600 characters            60     113   1    0.69   0.64    0.81   0.17     0.10
fixed 300, overlap 60          120      67   2    0.80   0.70    0.91   0.17     0.10
recursive, up to 300           120      56   3    0.85   0.77    1.00   0.17     0.30
one per section                210      32   6    0.75   0.70    0.91   0.17     0.00
semantic (threshold 0.5)       647      10  19    0.86   0.71    0.93   0.17     0.00
semantic, at least 200 chars     138      49   4    0.85   0.79    1.00   0.17     0.50
```

(Answers come from the simulated reader of lesson 8.1, so treat their sizes with care; recall is a real measurement.)

- **Fixed 150 has the highest recall and the worst answers.** Its fragments touch the right section and cut the fact in half: "A full charge of the Terra tablet lasts about" in one chunk, "18 hours" in the next. Recall flatters fragments.
- **Overlap rescues fixed windows**: 0.56 to 0.70 (significant, p = 0.001), by keeping sentences whole at boundaries.
- **Recursive splitting beats overlap** at the same budget: 0.77 against 0.70 (p = 0.006). Overlap spends part of the budget on repeated text; recursive splitting avoids cutting in the first place.
- **Semantic chunking without a minimum size** fragments these short guides into single sentences, because nearly every pair of neighbouring sentences is dissimilar. With a 200-character minimum it ties recursive splitting (0.79 and 0.77, a difference within the noise). Semantic chunking earns its cost on long, flowing prose with real topic shifts; on short structured documents it reduces to sentence splitting.
- **Nothing helps multi-hop questions** (0.17 everywhere). Chunking decides what one retrieval can find; a question that needs two documents needs a different approach (lessons 8.4, 8.7, 8.8).

### Contextual retrieval

```
  fixed 300 characters     recall 0.80 -> 0.82, accuracy 0.56 -> 0.56
  one per section          recall 0.54 -> 0.75, accuracy 0.51 -> 0.70
```

Section chunks without context are hard to find: "Specifications" does not name its product. Prepending "Atlas tablet user guide > Specifications" raises recall from 0.54 to 0.75. Fixed windows gain little, because their text usually already contains the product name and their label adds only the title.

### Chunk size

From the solutions, recursive chunking at the same budget:

```
   100  k=9   0.54
   200  k=6   0.70
   300  k=3   0.77
   500  k=1   0.68
   800  k=1   0.75
```

Too small and facts are split; too large and the budget holds only one chunk, so any retrieval error is fatal. The best size depends on the documents and the question types; here, about 300 characters. Sweep it on your own data.

A note on fairness: an earlier version of this comparison rounded the number of chunks to the nearest whole number, which let 800-character chunks use 300 tokens against a 200-token budget, and made them look best. Rounding down fixed it.

## In production

- **Start with recursive or structure-aware chunking** of a few hundred tokens, with titles and headings prepended (contextual retrieval), then measure.
- **Chunk in tokens**, with the embedding model's tokenizer, and stay under its maximum input length; longer text is silently truncated.
- **Keep tables, code blocks and lists whole** where possible; split them by rows or items with their headers repeated.
- **Store each chunk's position and parent** (document, section, page) for citations and for parent-child retrieval (lesson 8.7).
- **Re-chunking means re-embedding.** Choose with an evaluation before indexing millions of documents.
- **Contextual retrieval with a model-written context sentence** costs one model call per chunk at ingestion time, which prompt caching makes affordable (cache the document, vary the chunk). Measure whether it beats the title-and-heading version on your data.

## Pitfalls

- **Comparing chunkers at different context budgets.**
- **Trusting retrieval recall** when chunks are fragments.
- **Fixed windows with no overlap.**
- **Sections without their subject**, and no contextual retrieval.
- **Semantic chunking without a minimum size.**
- **One chunk size for every document type.**
- **Expecting chunking to fix multi-hop questions.**

## Exercises

See [exercises.md](exercises.md). Solutions: [chunking_solutions.py](chunking_solutions.py).

## Quiz

1. Why must chunkers be compared at an equal context budget?
2. Why did 150-character chunks have the highest recall and the lowest accuracy?
3. What does overlap fix, and what does it cost?
4. Why did semantic chunking need a minimum size here?
5. Why does contextual retrieval matter more for section chunks than for fixed windows?
6. Why does no chunker help multi-hop questions?

<details>
<summary>Answers</summary>

1. Otherwise chunkers with bigger chunks show the model more text and win for that reason alone.
2. Their fragments overlap the right section often (recall counts any overlap), but they cut facts in half, so the model cannot read the answer.
3. It keeps sentences that cross a boundary whole in at least one chunk; it costs repeated tokens in the budget.
4. In these short guides almost every pair of neighbouring sentences is dissimilar, so it split at nearly every sentence.
5. A section's text often does not name its subject; the prepended title and heading supply it. Fixed windows usually contain the product name already.
6. They need passages from two documents; chunking only changes what a single retrieval returns.

</details>

## Interview questions

1. **How do you choose a chunking strategy?** Build a retrieval and answer test set; compare recursive, structure-aware and semantic chunking and several sizes at an equal context budget; check per document type.
2. **What is contextual retrieval?** Prepending document-level context (title, heading, or a model-written situating sentence) to each chunk before indexing, so chunks remain findable out of context.
3. **Should chunks overlap?** For fixed windows, yes; for structure-aware chunking, usually not; measure, since overlap costs budget.
4. **How large should chunks be?** Large enough to hold a fact with its subject, small enough that several fit the budget; typically a few hundred tokens; sweep on your data.
5. **How do you chunk tables?** Keep rows with their headers, split large tables by rows, and consider rendering rows as sentences that name their subject.
6. **What goes wrong with naive fixed-size chunking?** Facts cut at boundaries, tables split, chunks without subjects, and misleadingly good recall numbers.
