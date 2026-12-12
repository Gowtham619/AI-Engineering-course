from aicourse.docset import load_docset
from aicourse.embedder import CourseEmbedder
from aicourse.rag import Retriever, guide_chunks
from aicourse.reader import answer_correct
from production import (IncrementalIndex, SemanticCache, assign_access, cache_tests, content_hash, edit_guides,
                        timed_answer, visible_to)

DS, MODEL = load_docset(), CourseEmbedder.load()


def test_incremental_index_embeds_only_changes():
    chunks = guide_chunks(DS)
    index = IncrementalIndex(MODEL)
    assert index.sync(chunks)["embedded"] == len(chunks)
    assert index.sync(chunks)["embedded"] == 0
    doc = next(iter(DS.guides))
    updated = edit_guides(chunks, {doc: 99})
    assert index.sync(updated) == {"embedded": 1, "removed": 0, "unchanged": len(chunks) - 1}
    assert "99-month" in index.search(f"warranty of the {DS.guides[doc].product}", 1)[0].text
    assert index.sync([c for c in updated if c.doc_id != doc])["removed"] == 7
    assert content_hash(chunks[0]) != content_hash(updated[[c.doc_id for c in updated].index(doc) + 3])


def test_access_filter_before_retrieval():
    chunks = assign_access(guide_chunks(DS))
    public = [c for c in chunks if visible_to("public")(c)]
    assert all("camera" not in c.title for c in public) and len(public) < len(chunks)
    assert visible_to("staff")(next(c for c in chunks if "camera" in c.title))
    index = IncrementalIndex(MODEL)
    index.sync(chunks)
    found = index.search("weight of the Pulse camera", 5, allowed=visible_to("public"))
    assert len(found) == 5 and all(c.metadata["audience"] == "public" for c in found)


def test_entity_keyed_cache_never_serves_another_products_answer():
    tests = cache_tests(DS)
    for entity_key, max_wrong in ((False, None), (True, 0)):
        cache = SemanticCache(MODEL, 0.7, entity_key)
        for q, *_ in tests:
            cache.put(q.text, q.answer)
        wrong = sum((a := cache.get(n)) is not None and not answer_correct(a, gold) for _, _, n, gold in tests)
        if max_wrong is None:
            assert wrong > 10
        else:
            assert wrong == 0
    assert SemanticCache.entities("what warranty does the Nova phone come with") == ("nova phone", "warranty")


def test_cost_grows_with_k():
    retriever = Retriever(guide_chunks(DS))
    from aicourse.reader import SimReader
    q = DS.questions[0].text
    small, large = timed_answer(q, retriever, SimReader(), 3), timed_answer(q, retriever, SimReader(), 20)
    assert large["tokens in"] > 3 * small["tokens in"] and large["cost"] > small["cost"]
