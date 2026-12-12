from aicourse.docset import load_docset
from chunking import recursive
from chunking_solutions import budget_k, mcnemar, size_sweep


def test_size_sweep_and_helpers():
    ds = load_docset()
    rows = dict((size, acc) for size, _, acc in size_sweep(ds, sizes=(100, 300)))
    assert rows[300] > rows[100]
    chunks = [c for g in ds.guides.values() for c in recursive(g, 300)]
    assert budget_k(chunks) >= 1
    assert mcnemar([True] * 5, [True] * 5) == 1.0 and mcnemar([False] * 12, [True] * 12) < 0.001
