import asyncio

import pytest

from aicourse.reviews_api import FakeReviewAPI, TransientError


def test_pages_cover_every_record_once():
    api = FakeReviewAPI(total=120, page_size=50, flaky=False)
    assert api.total_pages == 3
    pages = [asyncio.run(api.fetch_page(p)) for p in (1, 2, 3)]
    assert [len(p["items"]) for p in pages] == [50, 50, 20]
    assert pages[0]["total_pages"] == 3 and pages[2]["page"] == 3


def test_same_seed_gives_same_data():
    a = asyncio.run(FakeReviewAPI(flaky=False).fetch_page(4))
    b = asyncio.run(FakeReviewAPI(flaky=False).fetch_page(4))
    assert a == b


def test_data_contains_the_documented_flaws():
    api = FakeReviewAPI(total=120, page_size=120, flaky=False)
    items = asyncio.run(api.fetch_page(1))["items"]
    by_position = {i: item for i, item in enumerate(items, start=1)}
    assert by_position[40]["text"].strip() == ""
    assert by_position[60] == by_position[53]            # a repeated record
    assert by_position[97]["created_at"] == "not-a-date"
    assert isinstance(by_position[30]["rating"], str)
    assert by_position[25]["text"] != by_position[25]["text"].strip()


def test_flaky_pages_fail_then_succeed():
    api = FakeReviewAPI()
    page = next(p for p, n in api._failures_left.items() if n == 2)
    for _ in range(2):
        with pytest.raises(TransientError):
            asyncio.run(api.fetch_page(page))
    assert asyncio.run(api.fetch_page(page))["page"] == page


def test_unknown_page_is_a_permanent_error():
    with pytest.raises(ValueError):
        asyncio.run(FakeReviewAPI(flaky=False).fetch_page(0))


def test_returned_items_are_copies():
    api = FakeReviewAPI(flaky=False)
    asyncio.run(api.fetch_page(1))["items"][0]["text"] = "changed"
    assert asyncio.run(api.fetch_page(1))["items"][0]["text"] != "changed"
