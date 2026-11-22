import pytest

from context_builder_solutions import allocate, break_even_reuses, recall_at_k


def test_recall_grows_with_k_and_so_do_tokens():
    rows = recall_at_k((1, 3, 10))
    assert [r[1] for r in rows] == sorted(r[1] for r in rows) and rows[-1][1] == 1.0
    assert rows[0][2] < rows[1][2] < rows[2][2]


def test_break_even_and_allocation():
    assert break_even_reuses() == pytest.approx(0.25 / 0.9)
    assert break_even_reuses(2.0) == pytest.approx(1 / 0.9)
    plan = allocate(100_000, {"system": 2000}, 8000, {"documents": 3, "history": 1})
    assert plan["documents"] == 67_500 and plan["history"] == 22_500 and sum(plan.values()) == 100_000
    with pytest.raises(ValueError):
        allocate(1000, {"system": 900}, 200, {"documents": 1})
