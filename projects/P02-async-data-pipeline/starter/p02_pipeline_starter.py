"""P02 starter: fetch, validate, clean and store reviews.

Copy this file into your own repository as p02_pipeline.py and fill in the TODOs.
The brief is in ../README.md.

    uv run python p02_pipeline.py
"""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel

from aicourse.reviews_api import FakeReviewAPI

FetchPage = Callable[[int], Awaitable[dict[str, Any]]]
Sleep = Callable[[float], Awaitable[None]]


class Review(BaseModel):
    """TODO: declare the fields and the rules that make a review valid.

    Look at what the API returns before you decide. Which problems should be
    repaired, and which should cause the record to be rejected?
    """


@dataclass
class Report:
    """What happened in one run. Fill it in as the stages run."""
    pages: int = 0
    fetched: int = 0
    valid: int = 0
    invalid: int = 0
    duplicates: int = 0
    stored: int = 0
    retries: int = 0


async def fetch_all(fetch_page: FetchPage, report: Report, concurrency: int = 8,
                    sleep: Sleep = asyncio.sleep) -> list[dict[str, Any]]:
    """TODO: fetch every page concurrently, at most `concurrency` at a time.

    Retry temporary failures with backoff. Do not retry errors that cannot
    succeed. `sleep` is a parameter so your tests do not have to wait.
    """
    raise NotImplementedError


def validate(records: list[dict[str, Any]], report: Report) -> tuple[list[Review], list[dict[str, Any]]]:
    """TODO: return (valid reviews, rejects). Keep the reason for each reject."""
    raise NotImplementedError


def to_frame(reviews: list[Review], report: Report) -> pd.DataFrame:
    """TODO: one row per unique id, sorted, with a `label` column from the rating."""
    raise NotImplementedError


def store(df: pd.DataFrame, path: Path, report: Report) -> None:
    """TODO: write JSON Lines, one review per line."""
    raise NotImplementedError


async def run_pipeline(fetch_page: FetchPage, out_path: Path, concurrency: int = 8,
                       sleep: Sleep = asyncio.sleep) -> Report:
    """TODO: run the four stages and return the report."""
    raise NotImplementedError


def main() -> None:
    api = FakeReviewAPI(latency=0.05)
    report = asyncio.run(run_pipeline(api.fetch_page, Path("reviews.jsonl")))
    print(report, f"({api.calls} API calls, peak concurrency {api.peak_in_flight})")


if __name__ == "__main__":
    main()
