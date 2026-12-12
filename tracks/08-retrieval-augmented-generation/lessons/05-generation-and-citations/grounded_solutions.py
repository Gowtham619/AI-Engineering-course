"""Solutions for lesson 8.5.

    uv run python tracks/08-retrieval-augmented-generation/lessons/05-generation-and-citations/grounded_solutions.py
"""
from __future__ import annotations

import re

from aicourse.docset import load_docset
from aicourse.rag import Chunk, Retriever, guide_chunks
from aicourse.reader import SimReader, answer_correct
from grounded import CITE, SAME, check_answer, claim_terms, run, terms_in


# 1. Show the evidence: the source sentence that supports the answer --------------------------------------------------------

def evidence(reply: str, question: str, chunks: list[Chunk]) -> str | None:
    """The first source sentence containing every claim term, quoted with its source number, so a reader can
    verify the answer at a glance."""
    claims = claim_terms(reply, question)
    if not claims:
        return None
    for i, c in enumerate(chunks, 1):
        for sentence in re.split(r"(?<=\.)\s+", c.text):
            if terms_in(claims, f"{c.label} {sentence}"):
                return f'[{i}] "{sentence.strip()}"'
    return None


# 2. How good is the guard as a detector? ----------------------------------------------------------------------------------

def guard_confusion(docset, retriever, llm, k: int = 5) -> dict[str, dict[str, int]]:
    """Over every question, prompt without the refusal instruction: does 'not grounded' flag the wrong answers?
    Counted overall and by question kind."""
    from collections import defaultdict
    counts = defaultdict(lambda: {"wrong, flagged": 0, "wrong, missed": 0, "right, flagged": 0, "right, passed": 0})
    for q, chunks, reply in run(docset.questions, retriever, llm, k, f"{CITE} {SAME}"):
        check = check_answer(reply, q.text, chunks)
        if check.refused:
            continue
        right = answer_correct(reply, q.answer)
        key = f"{'right' if right else 'wrong'}, {'flagged' if not check.grounded else ('passed' if right else 'missed')}"
        counts["all"][key] += 1
        counts[q.kind][key] += 1
    return dict(counts)


if __name__ == "__main__":
    docset = load_docset()
    retriever, llm = Retriever(guide_chunks(docset)), SimReader()
    q = next(q for q in docset.questions if q.kind == "single")
    chunks = retriever.search(q.text, 5)
    reply = next(r for _, _, r in run([q], retriever, llm, 5, CITE))
    print(f"{q.text!r}\n  answer:   {reply}\n  evidence: {evidence(reply, q.text, chunks)}")
    counts = guard_confusion(docset, retriever, llm)
    print(f"\nguard over all {len(docset.questions)} questions, answers that did not refuse:")
    for kind, c in counts.items():
        print(f"  {kind:13} {c}")
