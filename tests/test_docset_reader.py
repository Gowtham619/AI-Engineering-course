import re
from collections import Counter

from aicourse.docset import load_docset
from aicourse.reader import (REFUSAL, SimReader, answer_correct, attribute_of, citations, find_values, parse_sources,
                             rag_prompt)

DS = load_docset()


def oracle(q):
    return [(f"{DS.guides[g].product} user guide > {s}", dict(DS.guides[g].sections())[s]) for g, s in q.support]


def ask(question, passages, instructions="", seed=0):
    return SimReader(seed).complete([{"role": "user", "content": rag_prompt(question, passages, instructions)}]).text


def test_docset_shape_and_answers_are_in_their_support():
    assert load_docset().questions == DS.questions and len(DS.guides) == 30
    assert Counter(q.kind for q in DS.questions) == {"single": 90, "multi": 30, "unanswerable": 12, "compare": 10}
    for q in DS.questions:
        if q.kind == "single":
            g, section = q.support[0]
            value = re.sub(r"[^\w]", "", q.answer.split()[0])
            assert value in dict(DS.guides[g].sections())[section]


def test_three_formats_carry_the_same_facts():
    g = next(iter(DS.guides.values()))
    value = str(g.facts["warranty"])
    for text in (g.markdown(), g.html(), g.pdf_text()):
        assert value in text and g.product in text
    assert "<nav>" in g.html() and "Page 1 of" in g.pdf_text() and "\f" in g.pdf_text()
    assert set(DS.formats.values()) == {"markdown", "html", "pdf"}


def test_charger_partners_are_symmetric():
    by_name = {g.product: g for g in DS.guides.values()}
    for g in DS.guides.values():
        if g.charger_partner:
            partner = by_name[g.charger_partner]
            assert partner.charger_partner == g.product and partner.charger == g.charger


def test_prompt_parsing_and_attribute_detection():
    sources = parse_sources(rag_prompt("q", [("A user guide > Warranty", "line one\nline two"), ("B > Reset", "x")]))
    assert [(s.number, s.label, s.text) for s in sources] == [(1, "A user guide > Warranty", "line one line two"), (2, "B > Reset", "x")]
    assert attribute_of("how long is the warranty on the Nova phone") == "warranty"
    assert attribute_of("how long does the Nova phone take to charge") == "charge_time"
    assert attribute_of("how much does the Nova phone weigh") == "weight"


def test_values_in_tables_are_found():
    g = next(iter(DS.guides.values()))
    sources = parse_sources(rag_prompt("q", [(f"{g.product} user guide > Specifications", dict(g.sections())["Specifications"])]))
    found = find_values(sources, "weight")
    assert found and found[0][1] == str(g.facts["weight"]) and found[0][2] == g.product.lower()


def test_reader_answers_from_perfect_passages_and_cites():
    for q in [q for q in DS.questions if q.kind in ("single", "compare")][:40]:
        assert answer_correct(ask(q.text, oracle(q)), q.answer), q
    q = next(q for q in DS.questions if q.kind == "single")
    assert citations(ask(q.text, oracle(q), "Cite sources like [1].")) in ([1], [2])


def test_refusal_instruction_and_closed_book():
    q = next(q for q in DS.questions if q.kind == "single")
    refusals = sum(ask(q.text, [], "", seed=s) == REFUSAL for s in range(100))
    instructed = sum(ask(q.text, [], "If the sources do not contain the answer, say you don't know.", seed=s) == REFUSAL
                     for s in range(100))
    assert refusals < 60 < 85 < instructed


def test_answer_correct():
    assert answer_correct("The warranty of the X is 24 months [1].", "24 months")
    assert not answer_correct("The warranty of the X is 124 months.", "24 months")
    assert answer_correct(REFUSAL, None) and not answer_correct("It has a 6.1-inch screen.", None)
    assert not answer_correct(REFUSAL, "24 months") and answer_correct("The price is $299.", "$299")
