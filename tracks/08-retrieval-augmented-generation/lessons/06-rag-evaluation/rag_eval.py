"""Lesson 8.6: evaluating a RAG system. Metrics per stage, uncertainty, synthetic test sets, regression gates.

    uv run python tracks/08-retrieval-augmented-generation/lessons/06-rag-evaluation/rag_eval.py

Retrieval metrics are real measurements. Answer metrics use the simulated reader (lesson 8.1), so their
sizes are the simulator's; the evaluation code is what you would run on a real model's answers.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from aicourse.docset import load_docset
from aicourse.rag import INSTRUCTIONS, Chunk, Retriever, grounded, guide_chunks
from aicourse.reader import SimReader, answer_correct, citations, rag_prompt


# --- One record per question: everything needed to compute any metric later -------------------------------------------

@dataclass
class Record:
    qid: str
    kind: str
    question: str
    gold: str | None
    support: tuple
    retrieved: list[Chunk]
    reply: str
    extra: dict = field(default_factory=dict)


def relevant(chunk: Chunk, support) -> bool:
    return any(chunk.doc_id == d and chunk.section == s for d, s in support)


def run_pipeline(questions, retriever: Retriever, llm, k: int = 5, instructions: str = INSTRUCTIONS) -> list[Record]:
    records = []
    for q in questions:
        chunks = retriever.search(q.text, k)
        reply = llm.complete([{"role": "user", "content": rag_prompt(q.text, [(c.label, c.text) for c in chunks], instructions)}]).text
        records.append(Record(q.id, q.kind, q.text, q.answer, q.support, chunks, reply))
    return records


# --- Metrics --------------------------------------------------------------------------------------------------------------

def context_recall(r: Record) -> float | None:
    """Share of the supporting sections that were retrieved. None for questions with no support."""
    if not r.support:
        return None
    return sum(any(c.doc_id == d and c.section == s for c in r.retrieved) for d, s in r.support) / len(r.support)


def context_precision(r: Record) -> float | None:
    """Share of retrieved chunks that are supporting sections: how much of the context is useful."""
    if not r.support or not r.retrieved:
        return None
    return sum(relevant(c, r.support) for c in r.retrieved) / len(r.retrieved)


def reciprocal_rank(r: Record) -> float | None:
    if not r.support:
        return None
    return next((1 / i for i, c in enumerate(r.retrieved, 1) if relevant(c, r.support)), 0.0)


def correctness(r: Record) -> float:
    return float(answer_correct(r.reply, r.gold))


def faithfulness(r: Record) -> float:
    return float(grounded(r.reply, r.question, r.retrieved))


def refusal_rate(r: Record) -> float:
    return float(r.reply.startswith("I don't know"))


def citation_rate(r: Record) -> float | None:
    return None if r.reply.startswith("I don't know") else float(bool(citations(r.reply)))


METRICS = {"context recall": context_recall, "context precision": context_precision, "MRR": reciprocal_rank,
           "correctness": correctness, "faithfulness": faithfulness, "refusals": refusal_rate, "cited": citation_rate}


def summarize(records: list[Record], kinds=("all",)) -> dict[str, dict[str, float]]:
    out = {}
    for kind in kinds:
        subset = [r for r in records if kind == "all" or r.kind == kind]
        out[kind] = {}
        for name, metric in METRICS.items():
            values = [v for v in (metric(r) for r in subset) if v is not None]
            out[kind][name] = sum(values) / len(values) if values else float("nan")
    return out


# --- Uncertainty --------------------------------------------------------------------------------------------------------

def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval for the mean, by resampling questions with replacement."""
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def paired_bootstrap(a: list[float], b: list[float], n: int = 2000, seed: int = 0) -> float:
    """Share of resamples in which B does not beat A: a one-sided p-value for 'B is better'."""
    rng = random.Random(seed)
    idx = range(len(a))
    worse = 0
    for _ in range(n):
        sample = rng.choices(idx, k=len(a))
        worse += sum(b[i] - a[i] for i in sample) <= 0
    return worse / n


# --- A synthetic test set ---------------------------------------------------------------------------------------------------

def synthetic_questions(chunks: list[Chunk]) -> list:
    """Prompt: "Write a question that this passage answers." Stand-in: turn each fact sentence into a question by
    replacing its number with 'how many', which copies the document's wording, as model-written questions often
    do. Returns objects shaped like docset questions."""
    from aicourse.docset import Question
    out = []
    for c in chunks:
        for sentence in re.split(r"(?<=\.)\s+", c.text):
            m = re.search(r"(\d+)[- ](hours|minutes|months|month|seconds|g)\b", sentence)
            if not m or "Contact" in sentence:
                continue
            unit = {"month": "months", "g": "grams"}.get(m.group(2), m.group(2))
            text = sentence[:m.start()] + f"how many {unit}" + sentence[m.end():]
            text = re.sub(r"\.$", "", text).replace("-month", "")
            answer = f"{m.group(1)} {'g' if m.group(2) == 'g' else unit}"
            out.append(Question(f"syn{len(out)}", text, answer, "synthetic", ((c.doc_id, c.section),)))
    return out


# --- A regression gate -----------------------------------------------------------------------------------------------------

THRESHOLDS = {("single", "context recall"): 0.95, ("single", "correctness"): 0.95, ("compare", "correctness"): 0.80,
              ("unanswerable", "correctness"): 0.85, ("all", "faithfulness"): 0.90}


def gate(summary: dict[str, dict[str, float]], thresholds=THRESHOLDS) -> list[str]:
    """Metrics below their threshold, per question kind. Run in CI on every change to prompts, chunking, models or
    retrieval. Thresholds per kind: an overall average hides a collapse in a small kind (12 unanswerable
    questions are 8% of the set), and holds kinds this pipeline cannot do (multi-hop) against the rest."""
    return [f"{kind} {name} {summary[kind][name]:.2f} < {minimum:.2f}" for (kind, name), minimum in thresholds.items()
            if summary[kind][name] < minimum]


def names_a_product(question) -> bool:
    from aicourse.reader import PRODUCT
    return PRODUCT.search(question.text) is not None


if __name__ == "__main__":
    docset = load_docset()
    chunks = guide_chunks(docset)
    retriever, llm = Retriever(chunks), SimReader()

    print("1. the metric suite, by question kind (k=5)")
    records = run_pipeline(docset.questions, retriever, llm, 5)
    s = summarize(records, ("all", "single", "multi", "compare", "unanswerable"))
    names = list(METRICS)
    print(f"   {'kind':13} " + " ".join(f"{n:>17}" for n in names))
    for kind, row in s.items():
        print(f"   {kind:13} " + " ".join(f"{row[n]:>17.2f}" for n in names))

    print("\n2. uncertainty: correctness with a 95% bootstrap interval")
    for k in (1, 3, 5):
        values = [correctness(r) for r in run_pipeline(docset.questions, retriever, llm, k)]
        lo, hi = bootstrap_ci(values)
        print(f"   k={k}: {sum(values) / len(values):.3f}  [{lo:.3f}, {hi:.3f}]  (n={len(values)})")
    a = [correctness(r) for r in run_pipeline(docset.questions, retriever, llm, 3)]
    b = [correctness(r) for r in run_pipeline(docset.questions, retriever, llm, 5)]
    print(f"   k=5 better than k=3? paired bootstrap p = {paired_bootstrap(a, b):.3f}")
    small = docset.questions[::5]
    a2 = [correctness(r) for r in run_pipeline(small, retriever, llm, 3)]
    b2 = [correctness(r) for r in run_pipeline(small, retriever, llm, 5)]
    print(f"   the same comparison on {len(small)} questions: {sum(a2) / len(a2):.3f} vs {sum(b2) / len(b2):.3f}, p = {paired_bootstrap(a2, b2):.3f}")

    print("\n3. a synthetic test set: does it rank retrievers the way the real questions do?")
    synthetic = synthetic_questions(chunks)
    print(f"   {len(synthetic)} synthetic questions, e.g. {synthetic[0].text!r} -> {synthetic[0].answer!r}")
    generic = [q for q in synthetic if not names_a_product(q)]
    print(f"   {len(generic)} name no product, e.g. {generic[0].text!r}: ambiguous or about no product")
    filtered = [q for q in synthetic if names_a_product(q)]
    real = [q for q in docset.questions if q.kind == "single"]
    print(f"   {'retriever':22} {'real MRR':>9} {'synthetic MRR':>14} {'filtered':>9}")
    for label, alpha in (("BM25 only", 0.0), ("hybrid", 0.5), ("embeddings only", 1.0)):
        retriever.alpha = alpha
        mrr = lambda qs: sum(reciprocal_rank(Record(q.id, q.kind, q.text, q.answer, q.support, retriever.search(q.text, 10), ""))
                             for q in qs) / len(qs)
        print(f"   {label:22} {mrr(real):>9.3f} {mrr(synthetic):>14.3f} {mrr(filtered):>9.3f}")
    retriever.alpha = 0.5

    print("\n4. a regression gate")
    for label, instructions in (("current prompt", INSTRUCTIONS), ("refusal instruction deleted", "Cite the sources you use like [1].")):
        summary = summarize(run_pipeline(docset.questions, retriever, llm, 5, instructions), ("all", "single", "compare", "unanswerable"))
        failures = gate(summary)
        print(f"   {label:28} overall correctness {summary['all']['correctness']:.2f}  "
              f"{'PASS' if not failures else 'FAIL: ' + '; '.join(failures)}")
