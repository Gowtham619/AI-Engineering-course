from aicourse.docset import load_docset
from ingestion import Document, ingest
from ingestion_solutions import near_duplicates, table_to_sentences


def test_table_to_sentences():
    body = "| Property | Value |\n| Weight | 173 g |\n| Price | $213 |"
    assert table_to_sentences("Nova phone", body) == "The weight of the Nova phone is 173 g. The price of the Nova phone is $213."


def test_near_duplicates_find_copies_only():
    docs = ingest(load_docset())
    assert near_duplicates(docs) == []
    copy = Document("copy", docs[0].title, docs[0].sections)
    found = near_duplicates(docs + [copy])
    assert len(found) == 1 and found[0][2] == 1.0
