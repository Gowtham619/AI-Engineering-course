"""Lesson 8.9: RAG in production. Freshness, access control, caching, cost and latency budgets.

    uv run python tracks/08-rag/lessons/09-rag-in-production/production.py

Everything here is real measurement except the answers, which come from the simulated reader (lesson 8.1),
and the model latency and price, which are stated assumptions.
"""
from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field

import numpy as np

from aicourse.docset import load_docset
from aicourse.embedder import CourseEmbedder
from aicourse.llm import estimate_tokens
from aicourse.rag import INSTRUCTIONS, Chunk, Retriever, guide_chunks
from aicourse.reader import PRODUCT, SimReader, answer_correct, attribute_of, rag_prompt


# --- 1. Freshness: incremental indexing by content hash -------------------------------------------------------------------

def content_hash(chunk: Chunk) -> str:
    return hashlib.sha256(f"{chunk.label}\n{chunk.text}".encode()).hexdigest()


class IncrementalIndex:
    """Keeps one vector per chunk id with the hash it was computed from. `sync` re-embeds only chunks whose
    content changed, embeds new ones and deletes removed ones; a full rebuild re-embeds everything."""

    def __init__(self, model: CourseEmbedder) -> None:
        self.model, self.vectors, self.hashes, self.chunks = model, {}, {}, {}
        self.embedded = 0                                   # how many texts were sent to the embedder, ever

    def sync(self, chunks: list[Chunk]) -> dict[str, int]:
        current = {c.id: c for c in chunks}
        changed = [c for c in chunks if self.hashes.get(c.id) != content_hash(c)]
        removed = [cid for cid in self.vectors if cid not in current]
        if changed:
            vectors = self.model.encode([f"{c.label}\n{c.text}" for c in changed])
            for c, v in zip(changed, vectors):
                self.vectors[c.id], self.hashes[c.id], self.chunks[c.id] = v, content_hash(c), c
            self.embedded += len(changed)
        for cid in removed:
            del self.vectors[cid], self.hashes[cid], self.chunks[cid]
        return {"embedded": len(changed), "removed": len(removed), "unchanged": len(chunks) - len(changed)}

    def search(self, query: str, k: int = 3, allowed=None) -> list[Chunk]:
        ids = [cid for cid in self.vectors if allowed is None or allowed(self.chunks[cid])]
        if not ids:
            return []
        scores = np.stack([self.vectors[i] for i in ids]) @ self.model.encode([query])[0]
        return [self.chunks[ids[i]] for i in np.argsort(-scores)[:k]]


def edit_guides(chunks: list[Chunk], edits: dict[str, int]) -> list[Chunk]:
    """New warranty values for some guides: a documentation update."""
    out = []
    for c in chunks:
        if c.doc_id in edits and c.section == "Warranty":
            c = Chunk(c.id, c.doc_id, re.sub(r"\d+-month", f"{edits[c.doc_id]}-month", c.text), c.title, c.section, dict(c.metadata))
        out.append(c)
    return out


# --- 2. Access control ---------------------------------------------------------------------------------------------------

def assign_access(chunks: list[Chunk]) -> list[Chunk]:
    """Two audiences: the camera guides are staff-only (an unreleased line); everything else is public. In a real
    system this comes from the source system's permissions, synchronised with the documents."""
    for c in chunks:
        c.metadata["audience"] = "staff" if c.title.split()[1] == "camera" else "public"
    return chunks


def visible_to(user: str):
    return lambda c: user == "staff" or c.metadata["audience"] == "public"


# --- 3. A semantic cache --------------------------------------------------------------------------------------------------

@dataclass
class SemanticCache:
    """Answers stored by question embedding. A new question within `threshold` cosine of a stored one gets the
    stored answer. `entity_key` also requires the same product and attribute, the guard against near-misses."""
    model: CourseEmbedder
    threshold: float = 0.9
    entity_key: bool = False
    keys: list = field(default_factory=list)
    vectors: list = field(default_factory=list)
    answers: list = field(default_factory=list)

    @staticmethod
    def entities(question: str) -> tuple:
        m = PRODUCT.search(question)
        return (m.group(0).lower() if m else None, attribute_of(question))

    def get(self, question: str) -> str | None:
        if not self.vectors:
            return None
        sims = np.stack(self.vectors) @ self.model.encode([question])[0]
        for i in np.argsort(-sims):
            if sims[i] < self.threshold:
                return None
            if not self.entity_key or self.keys[i] == self.entities(question):
                return self.answers[i]
        return None

    def put(self, question: str, answer: str) -> None:
        self.keys.append(self.entities(question))
        self.vectors.append(self.model.encode([question])[0])
        self.answers.append(answer)


PARAPHRASES = {"battery": "what is the battery life of the {p}", "warranty": "how long is the warranty on the {p}",
               "reset": "how do I factory reset the {p}, how long do I hold the button", "weight": "what is the weight of the {p}",
               "price": "how much is the {p}"}


def cache_tests(docset):
    """(original question, paraphrase with the same answer, near-miss: the same question about another product,
    the near-miss's correct answer). A near-miss may itself be a cached question, so a hit is wrong only if the
    answer served is wrong."""
    from aicourse.reader import ATTRIBUTES
    by_name = {g.product: g for g in docset.guides.values()}
    products = sorted(g.product for g in docset.guides.values())
    tests = []
    for q in docset.questions:
        attribute = attribute_of(q.text)
        if q.kind != "single" or attribute not in PARAPHRASES:
            continue
        product = PRODUCT.search(q.text).group(0)
        other = next(p for p in products if p != product and p.split()[1] == product.split()[1])
        gold = ATTRIBUTES[attribute][2].format(v=by_name[other].facts[attribute])
        tests.append((q, PARAPHRASES[attribute].format(p=product), q.text.replace(product, other), gold))
    return tests


# --- 4. Cost and latency -------------------------------------------------------------------------------------------------

PRICE_PER_MILLION = {"input": 3.00, "output": 15.00}   # an assumed mid-sized model's price, dollars per million tokens
MODEL_SECONDS = {"first token": 0.6, "per output token": 0.012}   # assumed generation latency


def timed_answer(question: str, retriever: Retriever, llm, k: int) -> dict:
    t0 = time.perf_counter()
    chunks = retriever.search(question, k)
    t1 = time.perf_counter()
    prompt = rag_prompt(question, [(c.label, c.text) for c in chunks], INSTRUCTIONS)
    reply = llm.complete([{"role": "user", "content": prompt}]).text
    tokens_in, tokens_out = estimate_tokens(prompt), max(estimate_tokens(reply), 40)
    return {"retrieval ms": (t1 - t0) * 1000, "tokens in": tokens_in, "tokens out": tokens_out,
            "model s": MODEL_SECONDS["first token"] + tokens_out * MODEL_SECONDS["per output token"],
            "cost": tokens_in / 1e6 * PRICE_PER_MILLION["input"] + tokens_out / 1e6 * PRICE_PER_MILLION["output"]}


if __name__ == "__main__":
    docset, model, llm = load_docset(), CourseEmbedder.load(), SimReader()
    chunks = guide_chunks(docset)

    print("1. freshness: incremental indexing by content hash")
    index = IncrementalIndex(model)
    print(f"   first sync:  {index.sync(chunks)}")
    print(f"   no changes:  {index.sync(chunks)}")
    edits = dict(zip(list(docset.guides)[:3], (36, 6, 30)))
    retired = list(edits)[2]
    updated = edit_guides(chunks, edits)
    print(f"   3 warranties edited: {index.sync(updated)}")
    print(f"   one guide retired:   {index.sync([c for c in updated if c.doc_id != retired])}")
    print(f"   texts embedded in total: {index.embedded} (four full rebuilds would have embedded {4 * len(chunks)})")
    for doc, months in edits.items():
        if doc == retired:
            continue
        q = f"what warranty does the {docset.guides[doc].product} come with"
        reply = llm.complete([{"role": "user", "content": rag_prompt(q, [(c.label, c.text) for c in index.search(q)], INSTRUCTIONS)}]).text
        print(f"   {q!r} -> {reply!r} (now {months} months)")

    print("\n2. access control (camera guides are staff-only)")
    assign_access(chunks)
    retriever = Retriever(chunks)
    questions = [q for q in docset.questions if q.kind in ("single", "compare")]
    k = 5
    leaked = sum(any(c.metadata["audience"] == "staff" for c in retriever.search(q.text, k)) for q in questions)
    print(f"   no filter: a public user's context contains staff-only text for {leaked} of {len(questions)} questions")
    short = [len([c for c in retriever.search(q.text, k) if visible_to("public")(c)]) for q in questions]
    print(f"   filter after retrieval (top {k}, then drop): {sum(n < k for n in short)} questions get fewer than {k} passages "
          f"(as few as {min(short)})")
    public_index = Retriever([c for c in chunks if visible_to("public")(c)])
    print(f"   filter before retrieval (a separate public index): {len(public_index.chunks)} of {len(chunks)} chunks searchable, "
          f"0 leaks, always {k} passages")
    camera_q = next(q for q in questions if "camera" in q.text)
    for label, r in (("staff", retriever), ("public", public_index)):
        chunks_seen = r.search(camera_q.text, k)
        reply = llm.complete([{"role": "user", "content": rag_prompt(camera_q.text, [(c.label, c.text) for c in chunks_seen], INSTRUCTIONS)}]).text
        print(f"   {label:6} asks {camera_q.text!r}: {reply!r}")

    print("\n3. a semantic cache")
    tests = cache_tests(docset)
    print(f"   {len(tests)} cached questions; for each, a paraphrase (should be served) and a near-miss about another product")
    print(f"   e.g. {tests[0][0].text!r} / {tests[0][1]!r} / {tests[0][2]!r}")
    print(f"   {'cache':16} {'threshold':>9} {'paraphrases served':>19} {'near-misses served a wrong answer':>34}")
    for entity_key in (False, True):
        for threshold in (0.95, 0.9, 0.8, 0.7):
            cache = SemanticCache(model, threshold, entity_key)
            for q, *_ in tests:
                cache.put(q.text, q.answer)
            hits = sum(cache.get(p) == q.answer for q, p, _, _ in tests)
            wrong = sum((a := cache.get(n)) is not None and not answer_correct(a, gold) for _, _, n, gold in tests)
            print(f"   {'entity-keyed' if entity_key else 'embedding only':16} {threshold:>9.2f} {hits / len(tests):>19.2f} {wrong / len(tests):>34.2f}")

    print("\n4. cost and latency per answer (model price is an assumption; retrieval time is measured)")
    retriever = Retriever(chunks)
    print(f"   {'k':>3} {'retrieval ms':>18} {'tokens in':>10} {'$ per answer':>13} {'$ per 1M answers':>17} {'correct':>8}")
    singles = [q for q in docset.questions if q.kind in ("single", "compare", "unanswerable")]
    for k in (3, 5, 10, 20):
        rows = [timed_answer(q.text, retriever, llm, k) for q in singles]
        correct = sum(answer_correct(llm.complete([{"role": "user", "content": rag_prompt(q.text, [(c.label, c.text) for c in retriever.search(q.text, k)], INSTRUCTIONS)}]).text, q.answer) for q in singles) / len(singles)
        mean = lambda key: sum(r[key] for r in rows) / len(rows)
        p95 = sorted(r["retrieval ms"] for r in rows)[int(0.95 * len(rows))]
        print(f"   {k:>3} {mean('retrieval ms'):>8.2f} (p95 {p95:.2f}) {mean('tokens in'):>10.0f} "
              f"{mean('cost'):>13.5f} {mean('cost') * 1e6:>17,.0f} {correct:>8.2f}")
