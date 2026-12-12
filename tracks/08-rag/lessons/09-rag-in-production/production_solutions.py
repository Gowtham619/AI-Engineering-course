"""Solutions for lesson 8.9.

    uv run python tracks/08-rag/lessons/09-rag-in-production/production_solutions.py
"""
from __future__ import annotations

from aicourse.docset import load_docset
from aicourse.embedder import CourseEmbedder
from aicourse.rag import INSTRUCTIONS, guide_chunks
from aicourse.reader import SimReader, rag_prompt
from production import IncrementalIndex, SemanticCache, edit_guides


# 1. A cache that knows where its answers came from ---------------------------------------------------------------------

class SourceAwareCache(SemanticCache):
    """Stores, with each answer, the documents it was built from; `invalidate(docs)` drops every answer that used a
    changed document. Without it, a fresh index still serves stale cached answers."""

    def __init__(self, model, threshold=0.9):
        super().__init__(model, threshold, entity_key=True)
        self.sources: list[set[str]] = []

    def put(self, question: str, answer: str, docs: set[str] = frozenset()) -> None:
        super().put(question, answer)
        self.sources.append(set(docs))

    def invalidate(self, changed: set[str]) -> int:
        keep = [i for i, s in enumerate(self.sources) if not s & changed]
        dropped = len(self.sources) - len(keep)
        for name in ("keys", "vectors", "answers", "sources"):
            setattr(self, name, [getattr(self, name)[i] for i in keep])
        return dropped


def changed_docs(index: IncrementalIndex, chunks) -> set[str]:
    """Documents whose chunks differ from what the index holds: to call before `sync`."""
    from production import content_hash
    current = {c.id for c in chunks}
    return {c.doc_id for c in chunks if index.hashes.get(c.id) != content_hash(c)} | \
           {index.chunks[cid].doc_id for cid in index.chunks if cid not in current}


# 2. A monthly budget ----------------------------------------------------------------------------------------------------

def monthly_cost(questions_per_day: int, cost_per_answer: float, cache_hit_rate: float, days: int = 30) -> float:
    """Model cost per month: cache hits cost nothing (their embedding cost is negligible here)."""
    return questions_per_day * days * (1 - cache_hit_rate) * cost_per_answer


if __name__ == "__main__":
    docset, model, llm = load_docset(), CourseEmbedder.load(), SimReader()
    chunks = guide_chunks(docset)
    index = IncrementalIndex(model)
    index.sync(chunks)
    doc = next(iter(docset.guides))
    q = f"what warranty does the {docset.guides[doc].product} come with"

    def ask(cache):
        hit = cache.get(q)
        if hit is not None:
            return hit + "  (from cache)"
        found = index.search(q)
        reply = llm.complete([{"role": "user", "content": rag_prompt(q, [(c.label, c.text) for c in found], INSTRUCTIONS)}]).text
        cache.put(q, reply, {c.doc_id for c in found})
        return reply

    for label, invalidate in (("cache without invalidation", False), ("source-aware cache", True)):
        index = IncrementalIndex(model)
        index.sync(chunks)
        cache = SourceAwareCache(model)
        print(f"{label}:\n  before the update: {ask(cache)}")
        updated = edit_guides(chunks, {doc: 48})
        changed = changed_docs(index, updated)
        index.sync(updated)
        if invalidate:
            print(f"  invalidated {cache.invalidate(changed)} cached answer(s) from {sorted(changed)}")
        print(f"  after the update:  {ask(cache)}")
    print(f"\n10,000 questions a day at $0.00146: ${monthly_cost(10_000, 0.00146, 0.0):,.0f} a month; "
          f"with a 30% cache hit rate ${monthly_cost(10_000, 0.00146, 0.3):,.0f}")
