# 8.5 Generation and citations

**Time:** about 3 hours. **Prerequisites:** 8.1 to 8.4. **Needs:** nothing beyond the base install.

**After this lesson you can:**

- Write a grounded-answer prompt: sources, citations, refusal, scope
- Order a long context so the important passages are not lost in the middle
- Verify citations and repair wrong source numbers automatically
- Check whether an answer is supported by its sources, and know what such a check cannot see

## Why it matters

Retrieval puts the right passage in front of the model; the generation step decides whether the model uses it. A model with the right passage can still answer from memory, mix in a neighbouring product's figure, invent a value when the passage is missing, cite the wrong source, or overlook a passage buried in the middle of a long prompt. Users judge the system by the answer, and an answer with a citation that does not say what the answer says is worse than no citation: it looks verified.

## Concept

### The grounded-answer prompt

```
Answer the question using only the numbered sources.
Cite the sources you use like [1].
If the sources do not contain the answer, say you don't know.
Use only information about the product asked about.
<sources>
[1] (Nova phone user guide > Warranty) The Nova phone comes with a 24-month warranty ...
[2] ...
</sources>
Question: ...
```

Each instruction targets one failure: **only the sources** (answering from memory), **cite** (unverifiable answers), **say you don't know** (invention), **scope** (facts about the wrong entity). Put the label (document and section) on every source: it tells the model what the passage is about and gives citations something human-readable.

### Lost in the middle

Models use information at the start and end of a long context more reliably than in the middle. With many passages, put the best ones at the edges: rank 1 first, rank 2 last, rank 3 second, and so on. Or retrieve fewer, better passages (reranking, lesson 7.8).

### Checking the answer

- **Citation check**: does each cited source actually contain what the answer says?
- **Groundedness check**: does *some* source support the claim? An unsupported claim is replaced with a refusal or flagged.
- **Groundedness is not correctness**: an answer can quote a real figure from a source and still answer the wrong question.

## Build it from scratch

[grounded.py](grounded.py) runs four experiments on the lesson 8.4 index. Answers come from the simulated reader, so the sizes are the simulator's; the checks are real code that works on any model's output.

```bash
uv run python tracks/08-retrieval-augmented-generation/lessons/05-generation-and-citations/grounded.py
```

### 1. Instructions

```
   instructions                         all  single  unanswerable
   none                                0.95    1.00          0.58
   say you don't know                  0.99    1.00          0.92
   only the product asked about        0.91    1.00          0.25
   both                                1.00    1.00          1.00
   both, and cite                      1.00    1.00          1.00
```

The interesting row is the third. Telling the model to use only facts about the product asked about, *without* telling it that it may say it doesn't know, makes unanswerable questions worse (0.58 to 0.25): it can no longer borrow a neighbour's figure, and with no permitted way out it invents one. Instructions interact; test them together.

### 2. Position in a long context

The supporting section placed at each position among 11 retrieved distractors:

```
   position     1     2     3     4     5     6     7     8     9    10    11    12
   correct   1.00  1.00  1.00  1.00  0.76  0.66  0.74  0.58  1.00  1.00  1.00  1.00
   retrieved order shuffled within the top 8, then 'ranked' ordering: 0.84
   retrieved order shuffled within the top 8, then 'edges' ordering: 1.00
```

The U-shape is the simulator's rule (a middle-third source overlooked 30% of the time), modelled on the published "lost in the middle" findings; real models show the shape with sizes that vary by model and context length. With a mediocre ranker, the supporting passage is often at ranks 2 to 8; edges ordering keeps ranks 1 to 8 out of the middle third and recovers the loss. With a good ranker and a short context, order barely matters.

### 3. Citation verification

The check extracts the answer's **claim terms**, the words it adds beyond the question ("24", "month"), and finds the sources containing all of them:

```python
claims = claim_terms(reply, question)
supporting = [i + 1 for i, c in enumerate(chunks) if claims and terms_in(claims, f"{c.label} {c.text}")]
citations_ok = refused or not claims or (bool(cited) and all(n in supporting for n in cited))
```

```
   90 answers, 7 flagged: 4 cite the wrong source number, 3 make a claim the check cannot find word for word in any source
   'The warranty of the Quill earbuds is 24 months. [3]': cited [3], claim ['24', 'warranty'] found in [2] -> repaired 'The warranty of the Quill earbuds is 24 months. [2]'
   'The charge time of the Atlas camera is 60 minutes. [4]': cited [4], claim ['60', 'minute', 'time'] found in no source
   after repair: 3 flagged
```

Wrong source numbers are repaired automatically. The other three are **false alarms**: the source says "Charging from empty takes 60 minutes", the answer says "charge time", and a word-matching check cannot see that they mean the same thing. That is the price of a cheap, explainable check.

### 4. A groundedness guard

Unanswerable questions, with the refusal instruction removed so the model invents:

```
   7 of 12 answers state something instead of refusing; 4 of them are flagged as unsupported by any source
     'what colours is the Umbra phone available in' -> 'The Umbra phone is available in black only.' grounded=False
     'what screen size does the Umbra tablet have' -> 'The Umbra tablet has a 1.4-inch screen.' grounded=False
     'does the Sable watch support wireless charging' -> 'The Sable watch does not support wireless charging.' grounded=True
   accuracy 0.42 -> 0.75 with the guard
   on single-fact questions the guard changes accuracy 1.00 -> 0.97
```

Replacing unsupported answers with a refusal lifts unanswerable accuracy from 0.42 to 0.75, at the cost of three false alarms on correct answers. The miss is instructive: "does **not** support wireless charging" adds only the word "not", which appears in other sentences of the guide ("is not covered"), so the check passes an invented negation.

### Grounded is not correct

From the solutions, the guard over all 142 questions:

```
  multi         {'wrong, flagged': 2, 'wrong, missed': 21, 'right, flagged': 0, 'right, passed': 5}
  single        {'wrong, flagged': 0, 'wrong, missed': 0, 'right, flagged': 3, 'right, passed': 87}
  unanswerable  {'wrong, flagged': 4, 'wrong, missed': 3, 'right, flagged': 0, 'right, passed': 0}
```

21 wrong multi-hop answers pass: they state the warranty of the product named in the question, a real figure from a real source, which is not what was asked. A groundedness check catches invention; it does not catch a well-supported answer to the wrong question. That needs evaluation against reference answers (lesson 8.6).

## In production

- **Put instructions in the system prompt**, sources in the user turn, the question last.
- **Ask for citations per sentence or per claim**, in a format you can parse (`[1]`, or structured output with source ids, lesson 6.4). Some APIs offer native citations that return the exact quoted span; use them where available.
- **Verify citations in code** before showing them: drop or repair any that do not contain the claim.
- **Show evidence**: the quoted source sentence next to the answer lets users verify at a glance (solutions).
- **Model-based groundedness checks** (an LLM judge asked "is every claim supported by these sources?") catch paraphrases a lexical check misses, at the cost of a call; lesson 8.6 measures one.
- **Let the model refuse**, and make refusals useful: say what was searched and suggest where to look.

## Pitfalls

- **No refusal instruction**, or a scope instruction without one.
- **Long contexts in retrieval order** with a weak ranker.
- **Showing citations nobody checked.**
- **Treating "grounded" as "correct".**
- **Lexical checks on paraphrased answers** without measuring their false-alarm rate.
- **Negations and comparisons**, which word-level checks cannot verify.

## Exercises

See [exercises.md](exercises.md). Solutions: [grounded_solutions.py](grounded_solutions.py).

## Quiz

1. What failure does each of the four prompt instructions target?
2. Why did the scope instruction alone make unanswerable questions worse?
3. What does edges ordering do, and when does it matter?
4. What are claim terms, and how do they verify a citation?
5. Why did the check flag "The charge time of the Atlas camera is 60 minutes" as unsupported?
6. Why can an answer be grounded and wrong?

<details>
<summary>Answers</summary>

1. Only the sources: answering from memory. Cite: unverifiable answers. Say you don't know: invention. Scope: facts about the wrong entity.
2. It removed the option of borrowing a neighbour's value without giving the model a way out, so it invented values instead.
3. It places the best-ranked passages at the start and end of the context, the worst in the middle; it matters with long contexts and imperfect ranking.
4. The words an answer adds beyond the question; a citation is verified if the cited source contains all of them.
5. The source says "Charging from empty takes 60 minutes"; the answer's word "time" appears in no source. A false alarm from paraphrase.
6. It can state a value that really appears in a source but belongs to a different entity or question, as in the multi-hop answers.

</details>

## Interview questions

1. **How do you reduce hallucination in a RAG system?** Grounding instructions with a refusal option, good retrieval, citations, groundedness checks, and evaluation of faithfulness.
2. **How would you verify citations?** Check in code that each cited source contains the claim (lexical overlap or a model judge); repair or drop bad citations; measure false alarms.
3. **What is "lost in the middle" and how do you mitigate it?** Models under-use mid-context information; retrieve fewer, better passages, rerank, and put the best at the edges.
4. **Your RAG answers cite sources that do not support them. Causes?** Wrong numbering, the model merging sources, paraphrase, or invention with a citation attached; detect with a citation check.
5. **What is the difference between faithfulness and correctness?** Faithfulness: supported by the provided sources. Correctness: matches the true answer. Each can fail without the other.
6. **When should the system refuse?** When retrieval finds nothing relevant or the answer cannot be supported; make the refusal useful.
