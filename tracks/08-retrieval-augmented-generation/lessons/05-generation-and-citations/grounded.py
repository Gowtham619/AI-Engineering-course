"""Lesson 8.5: generation and citations. Prompting for grounded answers and checking them.

    uv run python tracks/08-retrieval-augmented-generation/lessons/05-generation-and-citations/grounded.py

Answers come from the simulated reader (lesson 8.1), whose rules copy behaviour reported for real models:
distractors, invention when nothing is found, lost in the middle, occasional wrong citation numbers. The
numbers show the shape of each effect and how to measure it, not its size on a real model. The checks
(citation verification, groundedness) are real code that works the same on any model's output.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from aicourse.docset import load_docset
from aicourse.rag import Chunk, Retriever, guide_chunks
from aicourse.reader import REFUSAL, SimReader, answer_correct, citations, rag_prompt

CITE = "Cite the sources you use like [1]."
REFUSE = "If the sources do not contain the answer, say you don't know."
SAME = "Use only information about the product asked about."


# --- Context ordering ----------------------------------------------------------------------------------------------------

def order_context(chunks: list[Chunk], how: str) -> list[Chunk]:
    """'ranked': best first. 'reversed': best last. 'edges': best at both ends, weakest in the middle, because
    models attend least to the middle of a long context."""
    if how == "ranked":
        return list(chunks)
    if how == "reversed":
        return list(reversed(chunks))
    if how == "edges":
        front, back = chunks[0::2], chunks[1::2]
        return front + list(reversed(back))
    raise ValueError(how)


# --- Checking an answer against its sources ------------------------------------------------------------------------------

STOP = set("the a an of is are was in on for to and or with it its this that does do has have by be as at from "
           "what which how long much many".split())


def claim_terms(reply: str, question: str) -> set[str]:
    """The words the answer adds beyond the question: its claims. 'The warranty of the Quill earbuds is 24 months.'
    for 'what warranty does the Quill earbuds come with' -> {'24', 'month'}."""
    words = lambda text: {w.rstrip("s") if len(w) > 3 else w for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower().replace("$", " "))}
    return words(re.sub(r"\[\d+\]", "", reply)) - words(question) - STOP


def terms_in(terms: set[str], text: str) -> bool:
    found = {w.rstrip("s") if len(w) > 3 else w for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower().replace("$", " "))}
    return terms <= found


@dataclass
class Check:
    refused: bool
    claims: set[str]                # what the answer states beyond the question
    cited: list[int]                # source numbers it cites
    supporting: list[int]           # sources containing every claim term
    grounded: bool                  # some source supports the whole claim
    citations_ok: bool              # every cited source exists and supports the claim


def check_answer(reply: str, question: str, chunks: list[Chunk]) -> Check:
    """A lexical groundedness check: cheap, explainable, and strict. Production systems often add a model-based
    check (lesson 8.6) for paraphrased claims, which this one would flag as unsupported."""
    refused = reply.startswith("I don't know")
    claims = claim_terms(reply, question)
    supporting = [i + 1 for i, c in enumerate(chunks) if claims and terms_in(claims, f"{c.label} {c.text}")]
    cited = citations(reply)
    grounded = refused or not claims or bool(supporting)          # an answer that adds nothing claims nothing
    citations_ok = refused or not claims or (bool(cited) and all(n in supporting for n in cited))
    return Check(refused, claims, cited, supporting, grounded, citations_ok)


def repair_citations(reply: str, check: Check) -> str:
    """Replace wrong citation numbers with a source that actually contains the stated value."""
    if check.citations_ok or not check.supporting:
        return reply
    return re.sub(r"\[\d+\]", f"[{check.supporting[0]}]", reply)


def guarded_answer(reply: str, check: Check) -> str:
    """Refuse instead of returning a statement no source supports."""
    return reply if check.grounded else REFUSAL


# --- Experiments --------------------------------------------------------------------------------------------------------

def position_sweep(questions, retriever: Retriever, llm, n: int = 12) -> list[float]:
    """Accuracy when the supporting chunk is placed at each position among n - 1 distractors."""
    out = []
    for position in range(n):
        correct = 0
        for q in questions:
            gold = next(c for c in retriever.chunks if c.doc_id == q.support[0][0] and c.section == q.support[0][1])
            others = [c for c in retriever.search(q.text, n + 1) if c.id != gold.id][:n - 1]
            chunks = others[:position] + [gold] + others[position:]
            prompt = rag_prompt(q.text, [(c.label, c.text) for c in chunks], f"{CITE} {REFUSE} {SAME}")
            correct += answer_correct(llm.complete([{"role": "user", "content": prompt}]).text, q.answer)
        out.append(correct / len(questions))
    return out


def run(questions, retriever: Retriever, llm, k: int, instructions: str, how: str = "ranked", shuffle_top: bool = False):
    """shuffle_top imitates a weaker ranker: the order of the top 8 results is scrambled, so the supporting chunk
    is often not first."""
    import random
    for q in questions:
        chunks = retriever.search(q.text, k)
        if shuffle_top:
            top = chunks[:8]
            random.Random(q.id).shuffle(top)
            chunks = top + chunks[8:]
        chunks = order_context(chunks, how)
        reply = llm.complete([{"role": "user", "content": rag_prompt(q.text, [(c.label, c.text) for c in chunks],
                                                                    instructions)}]).text
        yield q, chunks, reply


def accuracy_by_kind(results) -> dict[str, float]:
    totals: dict[str, list[bool]] = {}
    for q, _, reply in results:
        for key in (q.kind, "all"):
            totals.setdefault(key, []).append(answer_correct(reply, q.answer))
    return {k: sum(v) / len(v) for k, v in totals.items()}


if __name__ == "__main__":
    docset = load_docset()
    retriever, llm = Retriever(guide_chunks(docset)), SimReader()
    questions = [q for q in docset.questions if q.kind in ("single", "unanswerable")]

    print("1. instructions (single-fact and unanswerable questions, k=5)")
    print(f"   {'instructions':34} {'all':>5} {'single':>7} {'unanswerable':>13}")
    for label, instructions in (("none", ""), ("say you don't know", REFUSE), ("only the product asked about", SAME),
                                ("both", f"{REFUSE} {SAME}"), ("both, and cite", f"{CITE} {REFUSE} {SAME}")):
        a = accuracy_by_kind(run(questions, retriever, llm, 5, instructions))
        print(f"   {label:34} {a['all']:>5.2f} {a['single']:>7.2f} {a['unanswerable']:>13.2f}")

    print("\n2. where the answer sits in a long context (single-fact questions, 12 sources: the supporting section")
    print("   plus 11 retrieved distractors, all instructions)")
    singles = [q for q in docset.questions if q.kind == "single"]
    print("   position " + " ".join(f"{p:>5}" for p in range(1, 13)))
    print("   correct  " + " ".join(f"{a:>5.2f}" for a in position_sweep(singles, retriever, llm)))
    for how in ("ranked", "edges"):
        a = accuracy_by_kind(run(singles, retriever, llm, 12, f"{CITE} {REFUSE} {SAME}", how, shuffle_top=True))
        print(f"   retrieved order shuffled within the top 8, then '{how}' ordering: {a['single']:.2f}")

    print("\n3. checking citations (single-fact questions, k=5, cite instruction)")
    results = list(run(singles, retriever, llm, 5, f"{CITE} {REFUSE} {SAME}"))
    checks = [(q, chunks, reply, check_answer(reply, q.text, chunks)) for q, chunks, reply in results]
    answered = [c for c in checks if not c[3].refused]
    bad = [c for c in answered if not c[3].citations_ok]
    wrong_number = [c for c in bad if c[3].supporting]
    print(f"   {len(answered)} answers, {len(bad)} flagged: {len(wrong_number)} cite the wrong source number, "
          f"{len(bad) - len(wrong_number)} make a claim the check cannot find word for word in any source")
    for q, chunks, reply, check in (wrong_number[:1] + [c for c in bad if not c[3].supporting][:1]):
        print(f"   {reply!r}: cited {check.cited}, claim {sorted(check.claims)} found in {check.supporting or 'no source'}"
              + (f" -> repaired {repair_citations(reply, check)!r}" if check.supporting else ""))
    repaired = [check_answer(repair_citations(r, c), q.text, ch) for q, ch, r, c in answered]
    print(f"   after repair: {sum(not c.citations_ok for c in repaired)} flagged")

    print("\n4. groundedness check on unanswerable questions, prompt without 'say you don't know'")
    unanswerable = [q for q in docset.questions if q.kind == "unanswerable"]
    rows = [(q, chunks, reply, check_answer(reply, q.text, chunks)) for q, chunks, reply in run(unanswerable, retriever, llm, 5, f"{CITE} {SAME}")]
    invented = [r for r in rows if not r[3].refused]
    caught = [r for r in invented if not r[3].grounded]
    print(f"   {len(invented)} of {len(rows)} answers state something instead of refusing; "
          f"{len(caught)} of them are flagged as unsupported by any source")
    for q, chunks, reply, check in invented[:3]:
        print(f"     {q.text!r} -> {reply!r} grounded={check.grounded}")
    guarded = [answer_correct(guarded_answer(r, c), q.answer) for q, ch, r, c in rows]
    print(f"   accuracy {sum(answer_correct(r, q.answer) for q, ch, r, c in rows) / len(rows):.2f} -> "
          f"{sum(guarded) / len(guarded):.2f} with the guard")
    singles_guarded = [answer_correct(guarded_answer(r, c), q.answer) for q, ch, r, c in checks]
    print(f"   on single-fact questions the guard changes accuracy "
          f"{sum(answer_correct(r, q.answer) for q, ch, r, c in checks) / len(checks):.2f} -> {sum(singles_guarded) / len(checks):.2f}")
