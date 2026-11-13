"""P02 reference solution: fetch, validate, clean and store reviews.

    uv run python projects/P02-async-data-pipeline/solution/p02_pipeline.py

Stages, each a small function that can be tested alone:

    fetch_all   pages from the API, concurrently, with retries and a rate limit
    validate    raw dictionaries -> Review objects, plus a list of rejects
    to_frame    Reviews -> a de-duplicated DataFrame with a sentiment label
    store       DataFrame -> a JSON Lines file
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field, ValidationError, field_validator

from aicourse.reviews_api import FakeReviewAPI, TransientError

FetchPage = Callable[[int], Awaitable[dict[str, Any]]]
Sleep = Callable[[float], Awaitable[None]]


class Review(BaseModel):
    id: int
    product: str
    rating: int = Field(ge=1, le=5)  # "4" is coerced to 4; "five", 0 and 9 are rejected
    text: str
    created_at: datetime

    @field_validator("text")
    @classmethod
    def clean_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("text must not be blank")
        return value


@dataclass
class Report:
    pages: int = 0
    fetched: int = 0
    valid: int = 0
    invalid: int = 0
    duplicates: int = 0
    stored: int = 0
    retries: int = 0


class RateLimiter:
    """Space calls at least 1/rate seconds apart."""

    def __init__(self, rate: float, clock: Callable[[], float] = time.monotonic,
                 sleep: Sleep = asyncio.sleep) -> None:
        self._interval = 1 / rate
        self._clock = clock
        self._sleep = sleep
        self._next_slot = 0.0

    async def wait(self) -> None:
        now = self._clock()
        delay = self._next_slot - now
        self._next_slot = max(now, self._next_slot) + self._interval
        if delay > 0:
            await self._sleep(delay)


async def fetch_with_retry(fetch_page: FetchPage, page: int, report: Report,
                           attempts: int = 4, base_delay: float = 0.5,
                           sleep: Sleep = asyncio.sleep) -> dict[str, Any]:
    """Retry temporary failures with exponential backoff. Other errors are not retried."""
    for attempt in range(attempts):
        try:
            return await fetch_page(page)
        except TransientError:
            if attempt == attempts - 1:
                raise
            report.retries += 1
            await sleep(base_delay * 2 ** attempt)
    raise ValueError("attempts must be at least 1")


async def fetch_all(fetch_page: FetchPage, report: Report, concurrency: int = 8,
                    limiter: RateLimiter | None = None,
                    sleep: Sleep = asyncio.sleep) -> list[dict[str, Any]]:
    """Fetch every page. The first page tells us how many there are."""
    semaphore = asyncio.Semaphore(concurrency)

    async def fetch(page: int) -> dict[str, Any]:
        async with semaphore:
            if limiter:
                await limiter.wait()
            return await fetch_with_retry(fetch_page, page, report, sleep=sleep)

    first = await fetch(1)
    rest = await asyncio.gather(*(fetch(p) for p in range(2, first["total_pages"] + 1)))
    pages = [first, *rest]
    report.pages = len(pages)
    records = [item for page in pages for item in page["items"]]
    report.fetched = len(records)
    return records


def validate(records: list[dict[str, Any]], report: Report) -> tuple[list[Review], list[dict[str, Any]]]:
    """Split records into valid Reviews and rejects. A reject keeps its reason."""
    reviews: list[Review] = []
    rejects: list[dict[str, Any]] = []
    for record in records:
        try:
            reviews.append(Review.model_validate(record))
        except ValidationError as e:
            reason = "; ".join(f"{err['loc'][0]}: {err['msg']}" for err in e.errors())
            rejects.append({"record": record, "reason": reason})
    report.valid, report.invalid = len(reviews), len(rejects)
    return reviews, rejects


def label_for(rating: int) -> str:
    return "positive" if rating >= 4 else "negative" if rating <= 2 else "neutral"


def to_frame(reviews: list[Review], report: Report) -> pd.DataFrame:
    """One row per unique review id, sorted by id, with a sentiment label."""
    df = pd.DataFrame([r.model_dump() for r in reviews],
                      columns=list(Review.model_fields))
    unique = df.drop_duplicates(subset="id").sort_values("id").reset_index(drop=True)
    report.duplicates = len(df) - len(unique)
    return unique.assign(label=unique["rating"].map(label_for))


def store(df: pd.DataFrame, path: Path, report: Report) -> None:
    """Write JSON Lines: one review per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_json(path, orient="records", lines=True, date_format="iso")
    report.stored = len(df)


async def run_pipeline(fetch_page: FetchPage, out_path: Path, concurrency: int = 8,
                       limiter: RateLimiter | None = None,
                       sleep: Sleep = asyncio.sleep) -> Report:
    report = Report()
    records = await fetch_all(fetch_page, report, concurrency, limiter, sleep)
    reviews, _rejects = validate(records, report)
    store(to_frame(reviews, report), out_path, report)
    return report


def main() -> None:
    api = FakeReviewAPI(latency=0.05)
    start = time.perf_counter()
    report = asyncio.run(run_pipeline(api.fetch_page, Path("reviews.jsonl"),
                                      limiter=RateLimiter(rate=100)))
    print(f"{report} in {time.perf_counter() - start:.1f}s "
          f"({api.calls} API calls, peak concurrency {api.peak_in_flight})")


if __name__ == "__main__":
    main()
