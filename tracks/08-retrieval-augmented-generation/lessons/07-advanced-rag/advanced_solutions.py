"""Solutions for lesson 8.7.

    uv run python tracks/08-retrieval-augmented-generation/lessons/07-advanced-rag/advanced_solutions.py
"""
from __future__ import annotations

import random

from aicourse.docset import load_docset
from aicourse.rag import Retriever, evaluate_rag, guide_chunks
from aicourse.reader import SimReader
from advanced import FIELDS, build_graph, extract_table, graph_run


# 1. Check the extraction against the source of truth -----------------------------------------------------------------------

def extraction_accuracy(table: dict, docset) -> dict[str, float]:
    """Field by field, the share of products whose extracted value matches the guide's facts. With a model doing
    the extraction this is the number to watch: one wrong row silently changes every aggregate answer."""
    by_name = {g.product: g for g in docset.guides.values()}
    out = {}
    for field in FIELDS:
        truth = {"water": lambda g: g.facts["water"]}.get(field, lambda g, f=field: int(g.facts[f]))
        out[field] = sum(table.get(p, {}).get(field) == truth(g) for p, g in by_name.items()) / len(by_name)
    return out


# 2. A graph with missing edges ------------------------------------------------------------------------------------------

def drop_edges(graph, share: float, seed: int = 0):
    """Remove a share of the relations, as an imperfect extractor would."""
    rng = random.Random(seed)
    pairs = sorted({tuple(sorted((a, b))) for a, rel in graph.items() for b in rel["shares charger with"]})
    dropped = set(rng.sample(pairs, round(share * len(pairs))))
    return {a: {"shares charger with": {b for b in rel["shares charger with"] if tuple(sorted((a, b))) not in dropped}}
            for a, rel in graph.items()}


if __name__ == "__main__":
    docset = load_docset()
    sections = guide_chunks(docset)
    print("extraction accuracy by field:", {f: round(v, 2) for f, v in extraction_accuracy(extract_table(sections), docset).items()})
    retriever, llm = Retriever(sections), SimReader()
    multi = [q for q in docset.questions if q.kind == "multi"]
    graph = build_graph(sections)
    for share in (0.0, 0.2, 0.5):
        g = drop_edges(graph, share)
        r = evaluate_rag(multi, lambda q: graph_run(q.text, g, retriever, llm))
        print(f"graph with {share:.0%} of edges missing: multi-hop correct {r['multi']['accuracy']:.2f}")
