"""Lesson 8.7: advanced RAG patterns. Parent-child retrieval, a knowledge graph, structured extraction.

    uv run python tracks/08-retrieval-augmented-generation/lessons/07-advanced-rag/advanced.py

Retrieval numbers are real; answers come from the simulated reader of lesson 8.1. Extraction (sentences to
graph edges and table rows) would be a model call per document in production; here it is regular expressions,
which is exactly right for these generated documents and much too optimistic for real ones.
"""
from __future__ import annotations

import re
from collections import defaultdict

from aicourse.docset import load_docset
from aicourse.llm import estimate_tokens
from aicourse.rag import INSTRUCTIONS, Chunk, Retriever, evaluate_rag, guide_chunks
from aicourse.reader import PRODUCT, SimReader, answer_correct, rag_prompt


def read(question: str, chunks: list[Chunk], llm) -> str:
    return llm.complete([{"role": "user", "content": rag_prompt(question, [(c.label, c.text) for c in chunks], INSTRUCTIONS)}]).text


# --- 1. Parent-child retrieval ---------------------------------------------------------------------------------------------

def sentence_children(parents: list[Chunk]) -> list[Chunk]:
    """Split each parent (a section) into sentences; each child remembers its parent."""
    children = []
    for p in parents:
        for i, sentence in enumerate(s for s in re.split(r"(?<=\.)\s+", p.text) if s.strip()):
            children.append(Chunk(f"{p.id}.{i}", p.doc_id, sentence, p.title, p.section, {"parent": p.id}))
    return children


def whole_guides(sections: list[Chunk]) -> list[Chunk]:
    """One parent per guide: all its sections, each led by its heading."""
    by_doc: dict[str, list[Chunk]] = defaultdict(list)
    for c in sections:
        by_doc[c.doc_id].append(c)
    return [Chunk(doc, doc, "\n".join(f"{c.section}: {c.text}" for c in cs), cs[0].title, "",
                  {"sections": [c.section for c in cs]}) for doc, cs in by_doc.items()]


def guide_children(guides: list[Chunk], sections: list[Chunk]) -> list[Chunk]:
    """Sentences of every section, each pointing at its whole guide."""
    return [Chunk(c.id, c.doc_id, c.text, c.title, c.section, {"parent": c.doc_id}) for c in sentence_children(sections)]


class ParentChildRetriever:
    """Match small chunks (precise), return their parents (complete context), without duplicates."""

    def __init__(self, parents: list[Chunk], children: list[Chunk] | None = None) -> None:
        self.parents = {p.id: p for p in parents}
        self.children = Retriever(children if children is not None else sentence_children(parents))

    def search(self, query: str, k: int) -> list[Chunk]:
        out: list[Chunk] = []
        for child in self.children.search(query, 4 * k):
            parent = self.parents[child.metadata["parent"]]
            if parent not in out:
                out.append(parent)
            if len(out) == k:
                break
        return out


# --- 2. A knowledge graph for relations ------------------------------------------------------------------------------------

def build_graph(chunks: list[Chunk]) -> dict[str, dict[str, set[str]]]:
    """product -> relation -> products. Extracted from the Compatibility sections ('It uses the same charger as
    the X'). A model would be prompted: "List (product, relation, product) triples stated in this passage"."""
    graph: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for c in chunks:
        subject = c.title.removesuffix(" user guide")
        for m in re.finditer(r"same charger as the ([A-Z]\w+ \w+)", c.text):
            graph[subject]["shares charger with"].add(m.group(1))
            graph[m.group(1)]["shares charger with"].add(subject)
    return graph


def graph_run(question: str, graph, retriever: Retriever, llm, k: int = 3):
    """Resolve 'the product that uses the same charger as X' through the graph, then retrieve once for the
    resolved question. No first retrieval hop is needed: the relation was extracted at indexing time."""
    m = re.search(r"the product that uses the same charger as the ([A-Z]\w+ \w+)", question)
    if m and graph.get(m.group(1), {}).get("shares charger with"):
        partner = sorted(graph[m.group(1)]["shares charger with"])[0]
        question = question.replace(m.group(0), f"the {partner}")
    chunks = retriever.search(question, k)
    return read(question, chunks, llm), chunks


# --- 3. Structured extraction for aggregate questions ---------------------------------------------------------------------

FIELDS = {"weight": (r"weight of the .+? is (\d+) g", int), "price": (r"price of the .+? is \$(\d+)", int),
          "water": (r"water resistance of the .+? is (\w+)", str), "battery": (r"lasts about (\d+) hours", int),
          "warranty": (r"(\d+)-month warranty", int)}


def extract_table(chunks: list[Chunk]) -> dict[str, dict]:
    """One row per product: {field: value}. A model would be prompted with a schema and asked to fill it."""
    rows: dict[str, dict] = defaultdict(dict)
    for c in chunks:
        product = c.title.removesuffix(" user guide")
        rows[product]["kind"] = product.split()[-1]
        for name, (pattern, cast) in FIELDS.items():
            m = re.search(pattern, c.text, re.IGNORECASE)
            if m:
                rows[product][name] = cast(m.group(1))
    return dict(rows)


def aggregate_questions(docset) -> list[tuple[str, str, callable]]:
    """(question, gold answer, query over the table). Questions about all products at once."""
    guides = list(docset.guides.values())
    out = []
    for kind in sorted({g.product.split()[-1] for g in guides}):
        group = [g for g in guides if g.product.endswith(kind)]
        heaviest = max(group, key=lambda g: g.facts["weight"])
        cheapest = min(group, key=lambda g: g.facts["price"])
        out.append((f"which {kind} is the heaviest", heaviest.product,
                    lambda t, kind=kind: max((p for p in t if t[p]["kind"] == kind), key=lambda p: t[p]["weight"])))
        out.append((f"which {kind} is the cheapest", cheapest.product,
                    lambda t, kind=kind: min((p for p in t if t[p]["kind"] == kind), key=lambda p: t[p]["price"])))
    heaviest = max(guides, key=lambda g: g.facts["weight"])
    cheapest = min(guides, key=lambda g: g.facts["price"])
    out.append(("which product is the heaviest of all", heaviest.product, lambda t: max(t, key=lambda p: t[p]["weight"])))
    out.append(("which product is the cheapest of all", cheapest.product, lambda t: min(t, key=lambda p: t[p]["price"])))
    for rating in ("IP67", "IP68"):
        n = sum(g.facts["water"] == rating for g in guides)
        out.append((f"how many products have a water resistance of {rating}", str(n),
                    lambda t, rating=rating: str(sum(r.get("water") == rating for r in t.values()))))
    return out


def rag_aggregate(question: str, retriever: Retriever, llm, k: int) -> str:
    """Plain RAG on an aggregate question, with a generous stand-in reader that reasons perfectly over the k passages
    it sees: it names the heaviest or cheapest product among them, or counts the ratings it can see. Its only
    handicap is the one every RAG reader has: it sees k passages, not the collection."""
    chunks = retriever.search(question, k)
    table = extract_table(chunks)
    kind = question.split()[1]
    if "heaviest" in question or "cheapest" in question:
        field, pick = ("weight", max) if "heaviest" in question else ("price", min)
        seen = [p for p, r in table.items() if (kind == "product" or r["kind"] == kind) and field in r]
        return pick(seen, key=lambda p: table[p][field]) if seen else "I don't know"
    rating = question.split()[-1]
    return str(sum(r.get("water") == rating for r in table.values()))


if __name__ == "__main__":
    docset = load_docset()
    sections = guide_chunks(docset)
    llm = SimReader()
    flat = Retriever(sections)

    print("1. parent-child retrieval (match sentences, return sections), all questions")
    sentences = Retriever(sentence_children(sections))
    parent_child = ParentChildRetriever(sections)
    guides = whole_guides(sections)
    to_guides = ParentChildRetriever(guides, guide_children(guides, sections))
    print(f"   {'retriever':28} {'k':>3} {'recall':>7} {'correct':>8} {'tokens':>7}")
    for label, retriever, k in (("sections", flat, 3), ("sentences", sentences, 3), ("sentences", sentences, 8),
                                ("sentences -> sections", parent_child, 3), ("sections", flat, 8), ("sections", flat, 13),
                                ("sentences -> whole guides", to_guides, 1), ("sentences -> whole guides", to_guides, 2)):
        used = []

        def run(q):
            chunks = retriever.search(q.text, k)
            used.append(sum(estimate_tokens(c.text) for c in chunks))
            return read(q.text, chunks, llm), chunks
        r = evaluate_rag(docset.questions, run)
        print(f"   {label:28} {k:>3} {r['all']['recall']:>7.2f} {r['all']['accuracy']:>8.2f} {sum(used) / len(used):>7.0f}")

    print("\n2. a knowledge graph for multi-hop questions")
    graph = build_graph(sections)
    edges = sum(len(v) for rel in graph.values() for v in rel.values()) // 2
    print(f"   {len(graph)} products, {edges} 'shares charger with' edges, e.g. Atlas tablet -> {sorted(graph['Atlas tablet']['shares charger with'])}")
    multi = [q for q in docset.questions if q.kind == "multi"]
    base = evaluate_rag(multi, lambda q: (read(q.text, flat.search(q.text, 3), llm), flat.search(q.text, 3)))
    via_graph = evaluate_rag(multi, lambda q: graph_run(q.text, graph, flat, llm))
    from aicourse.rag import supports_found
    from dataclasses import replace
    partner_recall = lambda search: sum(supports_found(replace(q, support=q.support[1:]), search(q)) for q in multi) / len(multi)
    print(f"   baseline k=3:      partner's section found {partner_recall(lambda q: flat.search(q.text, 3)):.2f}, "
          f"correct {base['multi']['accuracy']:.2f}, 1 retrieval")
    print(f"   graph, then k=3:   partner's section found {partner_recall(lambda q: graph_run(q.text, graph, flat, llm)[1]):.2f}, "
          f"correct {via_graph['multi']['accuracy']:.2f}, 1 retrieval")

    print("\n3. aggregate questions over all products")
    table = extract_table(sections)
    complete = sum(len(r) == len(FIELDS) + 1 for r in table.values())
    print(f"   extracted table: {len(table)} rows, {complete} with every field")
    questions = aggregate_questions(docset)
    print(f"   {len(questions)} questions, e.g. {questions[0][0]!r} -> {questions[0][1]!r}")
    groups = {"within one kind": lambda q: q.split()[1] != "product" and not q.startswith("how many"),
              "across all products": lambda q: q.split()[1] == "product", "counting": lambda q: q.startswith("how many")}
    print(f"   {'':32} " + " ".join(f"{g:>20}" for g in groups))
    for label, answer in (("RAG, k=5", lambda q, query: rag_aggregate(q, flat, llm, 5)),
                          ("RAG, k=20", lambda q, query: rag_aggregate(q, flat, llm, 20)),
                          ("query over the extracted table", lambda q, query: query(table))):
        cells = []
        for g, member in groups.items():
            subset = [(q, gold, query) for q, gold, query in questions if member(q)]
            cells.append(f"{sum(answer_correct(answer(q, query), gold) for q, gold, query in subset)}/{len(subset)}")
        print(f"   {label:32} " + " ".join(f"{c:>20}" for c in cells))
