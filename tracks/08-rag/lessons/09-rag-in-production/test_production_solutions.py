from aicourse.docset import load_docset
from aicourse.embedder import CourseEmbedder
from aicourse.rag import guide_chunks
from production import IncrementalIndex, edit_guides
from production_solutions import SourceAwareCache, changed_docs, monthly_cost


def test_invalidation_and_budget():
    ds, model = load_docset(), CourseEmbedder.load()
    chunks = guide_chunks(ds)
    index = IncrementalIndex(model)
    index.sync(chunks)
    doc = next(iter(ds.guides))
    assert changed_docs(index, edit_guides(chunks, {doc: 48})) == {doc}
    cache = SourceAwareCache(model)
    cache.put("what warranty does the Atlas tablet come with", "12 months", {doc})
    cache.put("what warranty does the Nova watch come with", "6 months", {"other"})
    assert cache.invalidate({doc}) == 1 and len(cache.answers) == 1
    assert monthly_cost(1000, 0.001, 0.5) == 15.0
