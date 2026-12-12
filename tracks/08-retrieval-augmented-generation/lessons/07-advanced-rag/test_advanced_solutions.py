from aicourse.docset import load_docset
from aicourse.rag import guide_chunks
from advanced import build_graph, extract_table
from advanced_solutions import drop_edges, extraction_accuracy


def test_extraction_accuracy_and_dropped_edges():
    ds = load_docset()
    sections = guide_chunks(ds)
    table = extract_table(sections)
    assert min(extraction_accuracy(table, ds).values()) == 1.0
    some = next(iter(table))
    table[some]["weight"] += 1
    assert extraction_accuracy(table, ds)["weight"] < 1.0
    graph = build_graph(sections)
    edges = lambda g: sum(len(r["shares charger with"]) for r in g.values()) // 2
    assert edges(drop_edges(graph, 0.2)) == edges(graph) - 3
