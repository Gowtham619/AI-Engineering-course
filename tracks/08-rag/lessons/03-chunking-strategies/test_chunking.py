import pytest

from aicourse.docset import load_docset
from aicourse.embedder import CourseEmbedder
from chunking import by_section, document_text, evaluate_chunker, fixed, recursive, semantic

DS = load_docset()
GUIDE = next(iter(DS.guides.values()))


def test_document_text_spans_cover_every_section():
    text, spans = document_text(GUIDE)
    assert [h for _, _, h in spans] == [t for t, _ in GUIDE.sections()]
    assert spans[0][0] == 0 and spans[-1][1] == len(text)
    assert all(text[a:b].startswith(h) for a, b, h in spans)


def test_fixed_chunks_and_overlap():
    plain, overlapped = fixed(GUIDE, 300), fixed(GUIDE, 300, 60)
    assert all(len(c.text) <= 300 and c.text for c in plain + overlapped)
    text, _ = document_text(GUIDE)
    assert text[240:300].strip() in overlapped[0].text and text[240:300].strip() in overlapped[1].text
    assert all(c.metadata["sections"] for c in plain)


def test_recursive_respects_the_size_and_prefers_paragraph_breaks():
    chunks = recursive(GUIDE, 300)
    assert all(len(c.text) <= 300 for c in chunks)
    starts = [c.text.split("\n")[0] for c in chunks]
    assert sum(s in [t for t, _ in GUIDE.sections()] for s in starts) >= len(chunks) // 2


def test_by_section_is_one_chunk_per_section():
    chunks = by_section(GUIDE)
    assert [c.section for c in chunks] == [t for t, _ in GUIDE.sections()]
    assert all(c.metadata["sections"] == [c.section] for c in chunks)


def test_semantic_minimum_size():
    model = CourseEmbedder.load()
    tiny, merged = semantic(GUIDE, model, 0.5), semantic(GUIDE, model, 0.5, 200)
    assert len(merged) < len(tiny)
    assert all(len(c.text) >= 150 for c in merged[:-1])


@pytest.fixture(scope="module")
def results():
    guides = list(DS.guides.values())
    return {name: evaluate_chunker(DS, [c for g in guides for c in chunker(g)]) for name, chunker in
            (("fixed", lambda g: fixed(g, 300)), ("recursive", lambda g: recursive(g, 300)),
             ("section", by_section), ("tiny", lambda g: fixed(g, 150)))}


def test_budget_is_respected(results):
    for r in results.values():
        assert r["k"] * r["tokens"] <= 200 or r["k"] == 1


def test_structure_beats_blind_cutting(results):
    assert results["recursive"]["all"]["accuracy"] > results["fixed"]["all"]["accuracy"] + 0.1
    assert results["tiny"]["all"]["recall"] > results["tiny"]["all"]["accuracy"] + 0.2      # recall flatters fragments


def test_contextual_retrieval_rescues_section_chunks():
    chunks = [c for g in DS.guides.values() for c in by_section(g)]
    assert evaluate_chunker(DS, chunks, contextual=True)["all"]["recall"] > \
        evaluate_chunker(DS, chunks, contextual=False)["all"]["recall"] + 0.1
