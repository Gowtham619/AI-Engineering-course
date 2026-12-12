"""Lesson 8.4: query transformation. Change the question before retrieval.

    uv run python tracks/08-retrieval-augmented-generation/lessons/04-query-transformation/query_transform.py

Each transformation is normally one model call. Here the "model" steps are small functions that do what a
model would be prompted to do (each docstring gives the prompt), so the experiment is offline, free and
repeatable. The retrieval measurements are real; answers come from the simulated reader of lesson 8.1.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from aicourse.docset import load_docset
from aicourse.rag import INSTRUCTIONS, Chunk, Retriever, evaluate_rag, guide_chunks, supports_found
from aicourse.reader import PARTNER, PRODUCT, SimReader, attribute_of, rag_prompt

K = 3


@dataclass
class Run:
    """What a pipeline did for one question: the reply, every chunk shown to the reader, model calls made."""
    reply: str
    chunks: list[Chunk]
    calls: int


def read(question: str, chunks: list[Chunk], llm) -> str:
    prompt = rag_prompt(question, [(c.label, c.text) for c in chunks], INSTRUCTIONS)
    return llm.complete([{"role": "user", "content": prompt}]).text


def dedupe(chunks: list[Chunk]) -> list[Chunk]:
    seen, out = set(), []
    for c in chunks:
        if c.id not in seen:
            seen.add(c.id)
            out.append(c)
    return out


# --- 1. Rewriting a follow-up into a standalone question ------------------------------------------------------------------

def rewrite_followup(history: list[str], question: str) -> str:
    """Prompt: "Rewrite the last question so it can be understood without the conversation. Keep its meaning."
    Stand-in: replace 'it'/'its' with the product named most recently in the conversation."""
    products = [m.group(0) for turn in history for m in PRODUCT.finditer(turn)]
    if not products or PRODUCT.search(question):
        return question
    product = products[-1]
    rewritten = re.sub(r"\bits\b", f"the {product}'s", question)
    rewritten = re.sub(r"\bit\b", f"the {product}", rewritten)
    return re.sub(r"^and\s+", "", rewritten)


FOLLOWUPS = {"battery": "and how long does its battery last", "warranty": "and what warranty does it come with",
             "reset": "and how long should I hold the power button to reset it", "weight": "and how much does it weigh",
             "price": "and what does it cost"}


def conversations(docset) -> list[tuple[list[str], str, object]]:
    """(history, follow-up, the original question with its answer): the same single-fact questions, asked as
    follow-ups after a first question about the same product."""
    out = []
    for q in docset.questions:
        attribute = attribute_of(q.text)
        if q.kind != "single" or attribute not in FOLLOWUPS:
            continue
        product = PRODUCT.search(q.text).group(0)
        opener = f"what is the water resistance of the {product}" if attribute != "water" else f"what does the {product} cost"
        out.append(([opener], FOLLOWUPS[attribute], q))
    return out


# --- 2. HyDE: search with a hypothetical answer ----------------------------------------------------------------------------

def hypothetical_answer(question: str, llm) -> str:
    """Prompt: "Write a short passage from a product guide that answers the question." (no sources, no refusal).
    The model's guess may be wrong; it is used only for its wording, never shown as an answer. A refusal has
    no useful wording, so it contributes nothing."""
    text = llm.complete([{"role": "user", "content": rag_prompt(question, [])}]).text
    return "" if text.startswith("I don't know") else text


def hyde_search(retriever: Retriever, question: str, llm, k: int = K) -> list[Chunk]:
    return retriever.search(question + " " + hypothetical_answer(question, llm), k)


# --- 3. Decomposition: one sub-question per entity ---------------------------------------------------------------------

def decompose(question: str) -> list[str]:
    """Prompt: "Split the question into simple questions that can each be answered from one document."
    Stand-in: a comparison of two products becomes one question per product."""
    products = [m.group(0) for m in PRODUCT.finditer(question)]
    if "heavier" in question.lower() and len(products) == 2:
        return [f"what is the weight of the {p}" for p in products]
    return [question]


def decomposed_run(question: str, retriever: Retriever, llm, k: int = K) -> Run:
    """Retrieve for each sub-question, split the budget between them, answer the original question."""
    subs = decompose(question)
    per = max(1, k // len(subs)) if len(subs) > 1 else k
    chunks = dedupe([c for s in subs for c in retriever.search(s, per)])
    return Run(read(question, chunks, llm), chunks, 1)


# --- 4. Multi-hop: retrieve, read, then ask the next question -------------------------------------------------------------

def next_hop(question: str, chunks: list[Chunk]) -> str | None:
    """Prompt: "Using these passages, rewrite the question with the unknown product replaced by its name, or say
    NONE." Stand-in: find the sentence naming the charger partner of the product in the question."""
    match = re.search(r"same charger as the ([A-Z]\w+ \w+)", question)
    if not match:
        return None
    anchor = match.group(1).lower()
    for c in chunks:
        if c.title.lower().startswith(anchor):
            found = PARTNER.search(c.text)
            if found:
                return re.sub(r"the product that uses the same charger as the [A-Z]\w+ \w+", f"the {found.group(1)}", question)
    return None


def iterative_run(question: str, retriever: Retriever, llm, k: int = K) -> Run:
    """Hop 1: retrieve for the question. If the passages reveal the unknown product, hop 2: retrieve for the
    rewritten question, and answer the rewritten question from both hops' passages (deduplicated, within 2k)."""
    first = retriever.search(question, k)
    rewritten = next_hop(question, first)
    if rewritten is None:
        return Run(read(question, first, llm), first, 1)
    second = retriever.search(rewritten, k)
    return Run(read(rewritten, dedupe(second + first)[:2 * k], llm), dedupe(first + second), 2)


# --- Evaluation ------------------------------------------------------------------------------------------------------

def build(docset) -> Retriever:
    """Section chunks with specification tables rendered as sentences (lesson 8.2's fix)."""
    return Retriever(guide_chunks(docset))


def baseline_run(question: str, retriever: Retriever, llm, k: int = K) -> Run:
    chunks = retriever.search(question, k)
    return Run(read(question, chunks, llm), chunks, 1)


def evaluate(questions, pipeline, retriever: Retriever, llm, k: int = K) -> dict:
    runs = {}

    def run(q):
        runs[q.id] = pipeline(q.text, retriever, llm, k)
        return runs[q.id].reply, runs[q.id].chunks

    result = evaluate_rag(questions, run)
    result["calls"] = sum(r.calls for r in runs.values()) / len(runs)
    result["chunks shown"] = sum(len(r.chunks) for r in runs.values()) / len(runs)
    return result


def recall_at(questions, search, k: int) -> float:
    return sum(supports_found(q, search(q.text, k)) for q in questions) / len(questions)


if __name__ == "__main__":
    docset = load_docset()
    retriever, llm = build(docset), SimReader()
    by_kind = lambda kind: [q for q in docset.questions if q.kind == kind]

    print("1. follow-up questions (the single-fact questions asked after a first question about the product)")
    convs = conversations(docset)
    for label, transform in (("as asked", lambda h, f: f), ("rewritten standalone", rewrite_followup)):
        recall = sum(supports_found(q, retriever.search(transform(h, f), K)) for h, f, q in convs) / len(convs)
        correct = sum(q.answer in read(transform(h, f), retriever.search(transform(h, f), K), llm) for h, f, q in convs) / len(convs)
        print(f"   {label:22} recall@{K} {recall:.2f}  correct {correct:.2f}   (n={len(convs)})")
    print(f"   example: {convs[0][0][0]!r} then {convs[0][1]!r} -> {rewrite_followup(*convs[0][:2])!r}")

    print("\n2. HyDE on single-fact questions: retrieval recall")
    singles = by_kind("single")
    for k in (1, 3):
        plain = recall_at(singles, retriever.search, k)
        hyde = recall_at(singles, lambda text, kk: hyde_search(retriever, text, llm, kk), k)
        print(f"   recall@{k}: question {plain:.2f}   question + hypothetical answer {hyde:.2f}")
    examples = [(q.text, hypothetical_answer(q.text, llm)) for q in singles[:6]]
    text, guess = next((t, g) for t, g in examples if g)
    print(f"   example: {text!r} -> hypothetical {guess!r}")
    print(f"   {sum(not hypothetical_answer(q.text, llm) for q in singles)} of {len(singles)} hypothetical answers were refusals (no expansion)")

    print("\n3 and 4. decomposition (comparisons) and iterative retrieval (multi-hop), k=3 per retrieval")
    print(f"   {'pipeline':22} {'kind':8} {'recall':>7} {'correct':>8} {'calls':>6} {'chunks':>7}")
    for kind, pipelines in (("compare", (("baseline", baseline_run), ("baseline, k=6", lambda q, r, l, k: baseline_run(q, r, l, 6)),
                                         ("decomposed", decomposed_run), ("decomposed, k=6", lambda q, r, l, k: decomposed_run(q, r, l, 6)))),
                            ("multi", (("baseline", baseline_run), ("baseline, k=6", lambda q, r, l, k: baseline_run(q, r, l, 6)),
                                       ("iterative", iterative_run))),
                            ("single", (("baseline", baseline_run), ("iterative", iterative_run)))):
        for label, pipeline in pipelines:
            r = evaluate(by_kind(kind), pipeline, retriever, llm)
            print(f"   {label:22} {kind:8} {r[kind]['recall']:>7.2f} {r[kind]['accuracy']:>8.2f} {r['calls']:>6.1f} {r['chunks shown']:>7.1f}")
