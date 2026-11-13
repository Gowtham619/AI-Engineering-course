import dataclasses
import json

import pytest

from data_models import (Chunker, Document, Invoice, KeywordRetriever, Retriever,
                         ScoredDocument, SentenceChunker, answer_context, parse_invoice)

DOCS = [
    Document("d1", "The cat sat on the mat."),
    Document("d2", "Dogs chase the cat around the garden."),
    Document("d3", "Stock prices fell sharply."),
]


def test_dataclass_gives_init_repr_and_eq():
    assert Document("a", "x") == Document("a", "x")
    assert repr(Document("a", "x")) == "Document(id='a', text='x', metadata={})"


def test_frozen_and_validated():
    doc = Document("a", "x")
    with pytest.raises(dataclasses.FrozenInstanceError):
        doc.text = "y"
    with pytest.raises(ValueError):
        Document("", "x")


def test_default_factory_gives_each_instance_its_own_dict():
    a, b = Document("a", "x"), Document("b", "y")
    a.metadata["lang"] = "en"
    assert b.metadata == {}


def test_scored_documents_sort_by_score_only():
    low, high = ScoredDocument(0.2, DOCS[0]), ScoredDocument(0.9, DOCS[1])
    assert sorted([low, high], reverse=True) == [high, low]


def test_abstract_class_cannot_be_instantiated_but_shares_code():
    with pytest.raises(TypeError):
        Chunker()
    chunks = SentenceChunker().chunk_document(Document("d", "One. Two.", {"lang": "en"}))
    assert [(c.id, c.text) for c in chunks] == [("d#0", "One."), ("d#1", "Two.")]
    assert chunks[0].metadata == {"lang": "en"}


def test_protocol_is_satisfied_without_inheritance():
    retriever = KeywordRetriever(DOCS)
    assert Retriever not in type(retriever).__mro__
    assert isinstance(retriever, Retriever)
    assert not isinstance(object(), Retriever)


def test_keyword_retriever_ranks_by_overlap():
    results = KeywordRetriever(DOCS).retrieve("cat mat", k=5)
    assert [r.document.id for r in results] == ["d1", "d2"]
    assert KeywordRetriever(DOCS).retrieve("cat mat", k=1)[0].document.id == "d1"


def test_code_written_against_the_protocol_accepts_a_fake():
    class FakeRetriever:
        def retrieve(self, query, k):
            return [ScoredDocument(1.0, Document("f", f"fake result for {query}"))]

    assert answer_context(FakeRetriever(), "anything") == "fake result for anything"


VALID = {"vendor": "  Acme Ltd ", "currency": "USD", "total": 30,
         "line_items": [{"description": "Widget", "amount": 10},
                        {"description": "Gadget", "amount": 20}]}


def test_valid_invoice_is_parsed_and_coerced():
    invoice = parse_invoice(json.dumps(VALID))
    assert isinstance(invoice, Invoice)
    assert invoice.vendor == "Acme Ltd"       # validator stripped it
    assert invoice.total == 30.0              # int coerced to float
    assert invoice.line_items[1].amount == 20.0


@pytest.mark.parametrize("change, message", [
    ({"currency": "GBP"}, "currency"),
    ({"total": 99}, "does not match line items"),
    ({"vendor": "   "}, "vendor must not be blank"),
    ({"line_items": []}, "line_items"),
    ({"total": "thirty"}, "total"),
])
def test_invalid_invoices_are_rejected_with_reasons(change, message):
    with pytest.raises(ValueError, match=message):
        parse_invoice(json.dumps({**VALID, **change}))


def test_malformed_json_is_rejected():
    with pytest.raises(ValueError):
        parse_invoice('{"vendor": "Acme"')
