"""Lesson 8.1: the RAG pipeline end to end: ingest, chunk, index, retrieve, augment, generate.

    uv run python tracks/08-retrieval-augmented-generation/lessons/01-rag-architecture/rag_basics.py

The documents are aicourse.docset's user guides. The reader is aicourse.reader.SimReader, a simulated model
whose rules are documented in its source; retrieval numbers are real measurements.
"""
from __future__ import annotations

import copy

from aicourse.docset import load_docset
from aicourse.llm import estimate_tokens
from aicourse.rag import Retriever, answer, evaluate_rag, section_chunks
from aicourse.reader import SimReader, rag_prompt


def build_index(docset) -> Retriever:
    """Ingest (the Markdown version of every guide), chunk (by section), index (hybrid BM25 + embeddings)."""
    chunks = [c for g in docset.guides.values() for c in section_chunks(g.id, g.markdown())]
    return Retriever(chunks)


def oracle_run(docset, llm):
    """Hand the reader exactly the supporting sections: the ceiling for any retriever."""
    def run(q):
        passages = [(f"{docset.guides[g].product} user guide > {s}", dict(docset.guides[g].sections())[s])
                    for g, s in q.support]
        from aicourse.rag import INSTRUCTIONS
        return llm.complete([{"role": "user", "content": rag_prompt(q.text, passages, INSTRUCTIONS)}]).text, []
    return run


def update_fact(docset, guide_id: str, attribute: str, value) -> None:
    """A documentation change, such as a warranty extended from 12 to 36 months."""
    docset.guides[guide_id].facts[attribute] = value


if __name__ == "__main__":
    docset = load_docset()
    index = build_index(docset)
    llm = SimReader()
    print(f"{len(docset.guides)} guides -> {len(index.chunks)} chunks; {len(docset.questions)} questions\n")
    print(f"{'pipeline':24} {'all':>6} {'single':>7} {'multi':>6} {'compare':>8} {'unanswerable':>13} "
          f"{'recall':>7} {'prompt tokens':>14}")
    configs = [("closed book", None, 0)] + [(f"RAG, top {k}", index, k) for k in (1, 3, 5, 10, 20)]
    for label, retriever, k in configs:
        prompts = []

        def run(q, retriever=retriever, k=k):
            reply, used = answer(q.text, retriever, llm, k)
            prompts.append(sum(estimate_tokens(c.text) for c in used))
            return reply, used
        r = evaluate_rag(docset.questions, run)
        print(f"{label:24} {r['all']['accuracy']:>6.2f} {r['single']['accuracy']:>7.2f} {r['multi']['accuracy']:>6.2f} "
              f"{r['compare']['accuracy']:>8.2f} {r['unanswerable']['accuracy']:>13.2f} "
              f"{(r['all']['recall'] if k else float('nan')):>7.2f} {sum(prompts) / len(prompts):>14.0f}")
    r = evaluate_rag(docset.questions, oracle_run(docset, llm))
    print(f"{'perfect retrieval':24} {r['all']['accuracy']:>6.2f} {r['single']['accuracy']:>7.2f} {r['multi']['accuracy']:>6.2f} "
          f"{r['compare']['accuracy']:>8.2f} {r['unanswerable']['accuracy']:>13.2f}")

    guide = next(g for g in docset.guides.values() if g.facts["warranty"] != 36)
    question = f"how long is the warranty on the {guide.product}"
    before = answer(question, index, llm)[0]
    updated = copy.deepcopy(docset)
    update_fact(updated, guide.id, "warranty", 36)
    after = answer(question, build_index(updated), llm)[0]
    print(f"\nthe documentation changes: {guide.product} warranty {guide.facts['warranty']} -> 36 months")
    print(f"  before re-indexing: {before}\n  after re-indexing:  {after}")
