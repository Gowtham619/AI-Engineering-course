import pytest

from aicourse.docset import load_docset
from ingestion import (JUNK, clean_fixed, evaluate_by_format, fixed_chunks, ingest, metadata_from, naive_ingest,
                       parse_html, parse_markdown, parse_pdf_text)

DS = load_docset()
GUIDE = next(iter(DS.guides.values()))
EXPECTED = [t for t, _ in GUIDE.sections()]


def test_all_three_parsers_recover_the_same_sections():
    for parser, raw in ((parse_markdown, GUIDE.markdown()), (parse_html, GUIDE.html()), (parse_pdf_text, GUIDE.pdf_text())):
        doc = parser(GUIDE.id, raw)
        assert [h.lower() for h, _ in doc.sections] == [t.lower() for t in EXPECTED], parser.__name__
        assert doc.title == f"{GUIDE.product} user guide"
        assert doc.metadata["updated"] == GUIDE.updated and doc.metadata["product"] == GUIDE.product


def test_html_boilerplate_is_dropped_and_tables_become_rows():
    doc = parse_html(GUIDE.id, GUIDE.html())
    text = " ".join(b for _, b in doc.sections)
    assert "cookie" not in text.lower() and "Copyright" not in text and "Home" not in text
    specs = dict(doc.sections)["Specifications"]
    assert f"| Weight | {GUIDE.facts['weight']} g |" in specs


def test_pdf_cleanup():
    doc = parse_pdf_text(GUIDE.id, GUIDE.pdf_text())
    text = "\n".join(b for _, b in doc.sections)
    assert "Page 1 of" not in text and "Example Devices Ltd -" not in text
    assert not any(line.endswith("-") for line in text.splitlines())
    assert f"| Weight | {GUIDE.facts['weight']} g |" in dict((h.lower(), b) for h, b in doc.sections)["specifications"]
    warranty = dict((h.lower(), b) for h, b in doc.sections)["warranty"]
    assert "covered." in warranty and "cove-" not in warranty


def test_metadata_and_dispatch():
    assert metadata_from("Nova phone user guide", "Last updated: 2026-01-02", "pdf") == \
        {"format": "pdf", "updated": "2026-01-02", "product": "Nova phone"}
    docs = ingest(DS)
    assert len(docs) == 30 and {d.metadata["format"] for d in docs} == {"markdown", "html", "pdf"}
    assert all(len(d.sections) == 7 for d in docs)


def test_fixed_chunks_overlap_and_cover_the_text():
    chunks = fixed_chunks("d", "x" * 1000, size=400, overlap=50)
    assert [len(c.text) for c in chunks] == [400, 400, 300] and chunks[1].id == "d@1"


def test_parsing_removes_junk_and_helps_answers():
    assert sum(bool(JUNK.search(c.text)) for c in naive_ingest(DS)) > 50
    assert not any(JUNK.search(c.text) for c in clean_fixed(DS))
    raw, parsed = evaluate_by_format(DS, naive_ingest(DS)), evaluate_by_format(DS, clean_fixed(DS))
    assert parsed["html"]["accuracy"] > raw["html"]["accuracy"] and parsed["pdf"]["accuracy"] >= raw["pdf"]["accuracy"]
