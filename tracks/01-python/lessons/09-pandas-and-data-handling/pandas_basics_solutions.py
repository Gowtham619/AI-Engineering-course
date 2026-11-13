"""Solutions to the coding exercises for lesson 1.9."""
from __future__ import annotations

import pandas as pd


def tickets_per_day(df: pd.DataFrame) -> pd.Series:
    """Exercise 1: tickets created on each calendar day, in date order."""
    return df.groupby(df["created_at"].dt.date)["ticket_id"].count()


def category_priority_table(df: pd.DataFrame) -> pd.DataFrame:
    """Exercise 2: a table of ticket counts, categories down and priorities across."""
    return pd.crosstab(df["category"], df["priority"])


def slowest_per_category(df: pd.DataFrame) -> pd.DataFrame:
    """Exercise 3: the resolved ticket that took longest in each category."""
    resolved = df.dropna(subset=["resolution_hours"])
    rows = resolved.groupby("category")["resolution_hours"].idxmax()
    return resolved.loc[rows, ["category", "ticket_id", "resolution_hours"]].reset_index(drop=True)


def train_test_split(df: pd.DataFrame, test_fraction: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exercise 4: a reproducible random split with no row in both parts."""
    test = df.sample(frac=test_fraction, random_state=seed)
    train = df.drop(test.index)
    return train, test


def plan_summary(joined: pd.DataFrame) -> pd.DataFrame:
    """Exercise 5: tickets and mean resolution time per plan, with unknown customers labelled."""
    return (
        joined.assign(plan=joined["plan"].fillna("unknown"))
        .groupby("plan")
        .agg(tickets=("ticket_id", "count"), mean_hours=("resolution_hours", "mean"))
        .sort_values("tickets", ascending=False)
    )
