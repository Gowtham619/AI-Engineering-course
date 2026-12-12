import pytest

from aicourse.docset import load_docset
from p12_docqa import (THRESHOLDS, DocQA, chunk, edges_order, evaluate, ingest, parse_html, parse_markdown, parse_pdf_text,
                       split)

DS = load_docset()


def test_every_format_parses_to_the_same_sections():
    guide = next(iter(DS.guides.values()))
    expected = [t.lower() for t, _ in guide.sections()]
    for parser, raw in ((parse_markdown, guide.markdown()), (parse_html, guide.html()), (parse_pdf_text, guide.pdf_text())):
        doc = parser(guide.id, raw)
        assert [h.lower() for h, _ in doc.sections] == expected, parser.__name__
        assert doc.metadata["product"] == guide.product and doc.metadata["updated"] == guide.updated
        text = " ".join(b for _, b in doc.sections)
        assert "cookie" not in text.lower() and "Page 1 of" not in text


def test_chunks_name_their_product_and_carry_metadata():
    chunks = chunk(ingest(DS))
    assert len(chunks) == 210 and {c.metadata["format"] for c in chunks} == {"markdown", "html", "pdf"}
    specs = [c for c in chunks if c.section.lower() == "specifications"]
    assert all(f"weight of the {c.metadata['product']} is" in c.text for c in specs)


def test_edges_order():
    assert edges_order([1, 2, 3, 4, 5]) == [1, 3, 5, 4, 2]


def test_answers_cite_valid_sources_and_refuse_when_unsupported():
    qa = DocQA(DS)
    a = qa.ask("what warranty does the Atlas tablet come with")
    assert a.citations_valid and a.grounded and "[" in a.text
    assert qa.ask("what colours is the Atlas tablet available in").text.startswith("I don't know")


def test_split_is_disjoint_and_stable():
    dev, test = split(DS.questions)
    assert not {q.id for q in dev} & {q.id for q in test} and len(dev) + len(test) == len(DS.questions)
    assert split(DS.questions)[0] == dev


def test_meets_every_threshold_on_test_questions():
    _, test = split(DS.questions)
    r = evaluate(DocQA(DS, k=5, alpha=0.3), test)
    for name, minimum in THRESHOLDS.items():
        assert r[name] >= minimum, name
