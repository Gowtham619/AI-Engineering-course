import pytest

from aicourse.docset import load_docset
from aicourse.reader import SimReader
from rag_basics import build_index
from rag_basics_solutions import cost_per_answer, failure_attribution


def test_failure_attribution_accounts_for_every_question():
    ds = load_docset()
    outcome = failure_attribution(ds, build_index(ds), SimReader(), k=5)
    assert sum(outcome.values()) == len(ds.questions)
    assert outcome["retrieval miss"] > outcome["reader error"]


def test_cost():
    assert cost_per_answer(1000, 100, 4.0, 20.0) == pytest.approx(0.006)
