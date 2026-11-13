"""Lesson 1.9: load, clean, summarize and join tabular data with pandas.

    uv run python tracks/01-python/lessons/09-pandas-and-data-handling/pandas_basics.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent


def load_tickets(path: Path = HERE / "tickets.csv") -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["created_at"])


def load_customers(path: Path = HERE / "customers.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def clean_tickets(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy. Each step fixes one problem found by inspecting the data."""
    df = df.drop_duplicates(subset="ticket_id")           # the same ticket exported twice
    df = df.dropna(subset=["text"])                       # a ticket with no text is useless here
    df = df.assign(
        category=df["category"].str.strip().str.lower(),  # " Technical " and "technical" are one category
        priority=df["priority"].fillna("normal"),         # missing priority means the default
        text=df["text"].str.strip(),
    )
    return df.reset_index(drop=True)


def tickets_per_category(df: pd.DataFrame) -> pd.Series:
    """Number of tickets in each category, largest first."""
    return df["category"].value_counts()


def resolution_by_priority(df: pd.DataFrame) -> pd.DataFrame:
    """Count, mean and median resolution time per priority. Unresolved tickets are skipped."""
    return (
        df.groupby("priority")["resolution_hours"]
        .agg(["count", "mean", "median"])
        .sort_values("mean")
    )


def add_text_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add columns computed from the text, using vectorized string methods."""
    return df.assign(
        word_count=df["text"].str.split().str.len(),
        mentions_urgent=df["text"].str.contains("urgent", case=False),
    )


def with_customers(tickets: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    """Attach each ticket's customer plan and country.

    A left join keeps every ticket, even one whose customer is unknown.
    validate= makes pandas raise if a customer appears twice, which would
    silently duplicate tickets.
    """
    return tickets.merge(customers, on="customer_id", how="left", validate="many_to_one")


def to_prompt_records(df: pd.DataFrame, columns: list[str]) -> list[dict]:
    """Rows as plain dictionaries, ready to format into a prompt or send to an API."""
    return df[columns].to_dict(orient="records")


def main() -> None:
    raw = load_tickets()
    tickets = clean_tickets(raw)
    print(f"{len(raw)} raw rows -> {len(tickets)} clean rows\n")
    print(tickets_per_category(tickets), "\n")
    print(resolution_by_priority(tickets).round(1), "\n")
    joined = with_customers(add_text_features(tickets), load_customers())
    print(joined.groupby("plan", dropna=False)["ticket_id"].count())


if __name__ == "__main__":
    main()
