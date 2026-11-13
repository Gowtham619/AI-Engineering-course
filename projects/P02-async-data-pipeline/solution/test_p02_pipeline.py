import asyncio
import json

import pandas as pd
import pytest

from aicourse.reviews_api import FakeReviewAPI, TransientError
from p02_pipeline import (RateLimiter, Report, Review, fetch_all, fetch_with_retry, label_for,
                          main, run_pipeline, store, to_frame, validate)


async def no_sleep(seconds):
    """Stands in for asyncio.sleep so backoff does not slow the tests down."""


GOOD = {"id": 1, "product": "kettle", "rating": 4, "text": "Good.",
        "created_at": "2026-01-05T10:00:00"}


# --- validate -----------------------------------------------------------------------

def test_valid_record_is_parsed_and_cleaned():
    report = Report()
    reviews, rejects = validate([{**GOOD, "rating": "4", "text": "  Good.\n"}], report)
    assert rejects == []
    assert reviews[0].rating == 4 and reviews[0].text == "Good."
    assert (report.valid, report.invalid) == (1, 0)


@pytest.mark.parametrize("change, reason", [
    ({"rating": 0}, "rating"),
    ({"rating": 9}, "rating"),
    ({"rating": "five"}, "rating"),
    ({"text": "   "}, "text"),
    ({"created_at": "not-a-date"}, "created_at"),
])
def test_invalid_records_are_rejected_with_a_reason(change, reason):
    report = Report()
    reviews, rejects = validate([{**GOOD, **change}], report)
    assert reviews == [] and report.invalid == 1
    assert rejects[0]["reason"].startswith(reason)
    assert rejects[0]["record"]["id"] == 1


# --- to_frame and store ---------------------------------------------------------------

def test_label_for():
    assert [label_for(r) for r in (1, 2, 3, 4, 5)] == [
        "negative", "negative", "neutral", "positive", "positive"]


def test_to_frame_removes_duplicates_sorts_and_labels():
    reviews = [Review(**{**GOOD, "id": i, "rating": r}) for i, r in [(3, 5), (1, 1), (3, 5), (2, 3)]]
    report = Report()
    df = to_frame(reviews, report)
    assert df["id"].tolist() == [1, 2, 3]
    assert df["label"].tolist() == ["negative", "neutral", "positive"]
    assert report.duplicates == 1


def test_to_frame_with_no_reviews():
    df = to_frame([], Report())
    assert len(df) == 0 and "label" in df.columns


def test_store_writes_one_json_object_per_line(tmp_path):
    report = Report()
    path = tmp_path / "nested" / "out.jsonl"
    store(to_frame([Review(**GOOD)], Report()), path, report)
    lines = path.read_text().splitlines()
    assert len(lines) == 1 and report.stored == 1
    assert json.loads(lines[0])["label"] == "positive"


# --- fetching -------------------------------------------------------------------------

def test_retry_recovers_from_temporary_failures_with_backoff():
    delays, calls = [], []

    async def record_sleep(seconds):
        delays.append(seconds)

    async def flaky(page):
        calls.append(page)
        if len(calls) < 3:
            raise TransientError
        return {"page": page}

    report = Report()
    result = asyncio.run(fetch_with_retry(flaky, 5, report, base_delay=0.5, sleep=record_sleep))
    assert result == {"page": 5}
    assert delays == [0.5, 1.0] and report.retries == 2


def test_retry_gives_up_and_does_not_retry_permanent_errors():
    async def always_down(page):
        raise TransientError

    with pytest.raises(TransientError):
        asyncio.run(fetch_with_retry(always_down, 1, Report(), attempts=2, sleep=no_sleep))

    api = FakeReviewAPI(total=10, page_size=5, flaky=False)
    with pytest.raises(ValueError):
        asyncio.run(fetch_with_retry(api.fetch_page, 99, Report(), sleep=no_sleep))
    assert api.calls == 1  # a page that does not exist is not retried


def test_fetch_all_respects_the_concurrency_limit():
    api = FakeReviewAPI(total=400, page_size=10, latency=0.001, flaky=False)
    report = Report()
    records = asyncio.run(fetch_all(api.fetch_page, report, concurrency=5, sleep=no_sleep))
    assert len(records) == 400 and report.pages == 40
    assert api.peak_in_flight == 5
    assert [r["id"] for r in records[:3]] == [1, 2, 3]  # page order is preserved


def test_rate_limiter_spaces_calls():
    now, waits = [0.0], []

    async def fake_sleep(seconds):
        waits.append(round(seconds, 3))

    async def scenario():
        limiter = RateLimiter(rate=10, clock=lambda: now[0], sleep=fake_sleep)
        for _ in range(3):
            await limiter.wait()
        now[0] = 5.0
        await limiter.wait()

    asyncio.run(scenario())
    assert waits == [0.1, 0.2]


# --- the whole pipeline ----------------------------------------------------------------

def test_pipeline_end_to_end(tmp_path):
    api = FakeReviewAPI()  # 1,200 dirty records over 24 flaky pages
    out = tmp_path / "reviews.jsonl"
    report = asyncio.run(run_pipeline(api.fetch_page, out, concurrency=8, sleep=no_sleep))

    assert report.pages == 24 and report.fetched == 1200
    assert report.fetched == report.valid + report.invalid
    assert report.valid == report.stored + report.duplicates
    assert (report.invalid, report.duplicates, report.stored) == (50, 20, 1130)
    assert report.retries == 14 and api.calls == 24 + 14
    assert api.peak_in_flight <= 8

    df = pd.read_json(out, lines=True)
    assert len(df) == 1130 and df["id"].is_unique
    assert df["rating"].between(1, 5).all()
    assert (df["text"] == df["text"].str.strip()).all() and (df["text"] != "").all()
    assert set(df["label"]) == {"positive", "negative", "neutral"}


def test_pipeline_is_deterministic(tmp_path):
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    for path in (first, second):
        asyncio.run(run_pipeline(FakeReviewAPI().fetch_page, path, sleep=no_sleep))
    assert first.read_text() == second.read_text()


def test_main_runs_and_writes_the_file(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    main()
    assert (tmp_path / "reviews.jsonl").exists()
    assert "stored=1130" in capsys.readouterr().out
