import pandas as pd
import pytest

from pandas_basics import (add_text_features, clean_tickets, load_customers, load_tickets,
                           resolution_by_priority, tickets_per_category, to_prompt_records,
                           with_customers)


@pytest.fixture
def raw():
    return load_tickets()


@pytest.fixture
def tickets(raw):
    return clean_tickets(raw)


def test_load_parses_dates(raw):
    assert len(raw) == 11
    assert raw["created_at"].iloc[0] == pd.Timestamp("2026-03-02 09:15")


def test_clean_removes_duplicates_and_textless_rows(raw, tickets):
    assert tickets["ticket_id"].tolist() == [1, 2, 3, 4, 5, 6, 8, 9, 10]
    assert len(raw) == 11  # cleaning returned a copy; the input is untouched


def test_clean_normalizes_categories_and_fills_priority(tickets):
    assert sorted(tickets["category"].unique()) == ["account", "billing", "technical"]
    assert tickets.loc[tickets["ticket_id"] == 4, "priority"].item() == "normal"
    assert tickets["priority"].isna().sum() == 0


def test_unresolved_ticket_keeps_its_missing_value(tickets):
    assert tickets["resolution_hours"].isna().sum() == 1  # ticket 6: not resolved yet


def test_tickets_per_category(tickets):
    assert tickets_per_category(tickets).to_dict() == {
        "technical": 4, "billing": 3, "account": 2}


def test_resolution_by_priority_skips_missing_values(tickets):
    summary = resolution_by_priority(tickets)
    assert summary.index.tolist() == ["high", "normal", "low"]  # sorted by mean
    assert summary.loc["high"].tolist() == [3, 4.0, 4.0]
    assert summary.loc["normal", "count"] == 3                   # 4 tickets, 1 unresolved
    assert summary.loc["normal", "mean"] == pytest.approx(20.833, abs=1e-3)
    assert summary.loc["low", "median"] == 60.0


def test_add_text_features(tickets):
    featured = add_text_features(tickets)
    assert featured["word_count"].iloc[0] == 9
    assert featured.loc[featured["mentions_urgent"], "ticket_id"].tolist() == [3, 8]
    assert "word_count" not in tickets.columns  # assign() returned a new frame


def test_left_join_keeps_tickets_with_unknown_customers(tickets):
    joined = with_customers(tickets, load_customers())
    assert len(joined) == len(tickets)
    assert joined.loc[joined["ticket_id"] == 1, "plan"].item() == "enterprise"
    assert joined.loc[joined["ticket_id"] == 9, "plan"].isna().all()
    assert joined["plan"].value_counts().to_dict() == {"pro": 4, "enterprise": 2, "free": 2}


def test_join_refuses_duplicate_customers(tickets):
    customers = pd.concat([load_customers(), load_customers().head(1)])
    with pytest.raises(pd.errors.MergeError):
        with_customers(tickets, customers)


def test_to_prompt_records(tickets):
    records = to_prompt_records(tickets.head(2), ["ticket_id", "category"])
    assert records == [{"ticket_id": 1, "category": "billing"},
                       {"ticket_id": 2, "category": "billing"}]
