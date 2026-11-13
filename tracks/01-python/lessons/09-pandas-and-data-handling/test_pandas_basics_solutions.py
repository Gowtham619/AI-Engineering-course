import datetime

import pytest

from pandas_basics import add_text_features, clean_tickets, load_customers, load_tickets, with_customers
from pandas_basics_solutions import (category_priority_table, plan_summary, slowest_per_category,
                                     tickets_per_day, train_test_split)


@pytest.fixture
def tickets():
    return clean_tickets(load_tickets())


def test_tickets_per_day(tickets):
    per_day = tickets_per_day(tickets)
    assert per_day[datetime.date(2026, 3, 2)] == 2
    assert per_day[datetime.date(2026, 3, 9)] == 1
    assert per_day.sum() == 9


def test_category_priority_table(tickets):
    table = category_priority_table(tickets)
    assert table.loc["technical", "high"] == 2
    assert table.loc["account", "high"] == 0
    assert table.to_numpy().sum() == 9


def test_slowest_per_category(tickets):
    slowest = slowest_per_category(tickets)
    assert slowest.set_index("category")["ticket_id"].to_dict() == {
        "account": 5, "billing": 10, "technical": 4}


def test_train_test_split_is_reproducible_and_disjoint(tickets):
    train, test = train_test_split(tickets, test_fraction=1 / 3, seed=0)
    assert len(train) == 6 and len(test) == 3
    assert set(train["ticket_id"]).isdisjoint(test["ticket_id"])
    again = train_test_split(tickets, test_fraction=1 / 3, seed=0)[1]
    assert test["ticket_id"].tolist() == again["ticket_id"].tolist()


def test_plan_summary(tickets):
    joined = with_customers(add_text_features(tickets), load_customers())
    summary = plan_summary(joined)
    assert summary.index[0] == "pro"
    assert summary.loc["unknown", "tickets"] == 1
    assert summary.loc["enterprise", "mean_hours"] == 3.0
