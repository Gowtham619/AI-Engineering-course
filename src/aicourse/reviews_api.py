"""A fake paged web API of product reviews, for project P02.

It behaves like a real, imperfect service: it is slow, it fails now and then,
and its data is dirty. Everything is generated from a seed, so every run is
identical and needs no network.

    api = FakeReviewAPI()
    page = await api.fetch_page(1)
    page["total_pages"], page["items"]
"""
from __future__ import annotations

import asyncio
import random
from typing import Any

PRODUCTS = ["kettle", "headphones", "backpack", "desk lamp", "keyboard", "water bottle",
            "office chair", "phone case"]

TEXTS = {
    1: ["Broke after two days. Avoid.", "Terrible quality, I want a refund."],
    2: ["Not great. It works but feels cheap.", "Disappointing for the price."],
    3: ["It is okay. Does the job, nothing special.", "Average. Neither good nor bad."],
    4: ["Good product, arrived quickly.", "Solid build and works as described."],
    5: ["Excellent! Exactly what I needed.", "Love it. Would buy again."],
}


class TransientError(Exception):
    """A temporary failure, like an HTTP 503. Retrying can succeed."""


class FakeReviewAPI:
    def __init__(self, total: int = 1200, page_size: int = 50, seed: int = 7,
                 latency: float = 0.0, flaky: bool = True) -> None:
        rng = random.Random(seed)
        self.page_size = page_size
        self._records = self._generate(total, rng)
        self.total_pages = -(-total // page_size)  # ceiling division
        # How many times each page fails before it succeeds.
        self._failures_left = {
            page: rng.choice([0, 0, 0, 1, 2]) if flaky else 0
            for page in range(1, self.total_pages + 1)
        }
        self.latency = latency
        self.calls = 0
        self.in_flight = 0
        self.peak_in_flight = 0

    @staticmethod
    def _generate(total: int, rng: random.Random) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for i in range(1, total + 1):
            rating = rng.randint(1, 5)
            record: dict[str, Any] = {
                "id": i,
                "product": rng.choice(PRODUCTS),
                "rating": rating,
                "text": rng.choice(TEXTS[rating]),
                "created_at": f"2026-{rng.randint(1, 6):02d}-{rng.randint(1, 28):02d}T"
                              f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:00",
            }
            # Deliberate flaws, the kinds real exports have.
            if i % 60 == 0:
                record = dict(records[i - 8])          # an earlier record repeated
            elif i % 40 == 0:
                record["text"] = "   "                 # blank text
            elif i % 55 == 0:
                record["rating"] = rng.choice([0, 9, "five"])  # invalid rating
            elif i % 97 == 0:
                record["created_at"] = "not-a-date"
            elif i % 30 == 0:
                record["rating"] = str(rating)         # a number sent as text: usable
            elif i % 25 == 0:
                record["text"] = f"  {record['text']}\n"  # stray whitespace: usable
            records.append(record)
        return records

    async def fetch_page(self, page: int) -> dict[str, Any]:
        """Return {"page", "total_pages", "items"}. Pages are numbered from 1.

        Raises TransientError for a temporary failure and ValueError for a
        page that does not exist.
        """
        self.calls += 1
        self.in_flight += 1
        self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        try:
            await asyncio.sleep(self.latency)
            if not 1 <= page <= self.total_pages:
                raise ValueError(f"page {page} does not exist")
            if self._failures_left[page] > 0:
                self._failures_left[page] -= 1
                raise TransientError(f"page {page}: service unavailable")
            start = (page - 1) * self.page_size
            items = [dict(r) for r in self._records[start:start + self.page_size]]
            return {"page": page, "total_pages": self.total_pages, "items": items}
        finally:
            self.in_flight -= 1
