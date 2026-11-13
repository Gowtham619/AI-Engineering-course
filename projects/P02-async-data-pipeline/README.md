# P02 Async data pipeline

**Track:** 1. **Time:** 8-10 hours. **Prerequisites:** lessons 1.3, 1.5, 1.7, 1.9.

## What you build

A pipeline that pulls 1,200 product reviews from a slow, unreliable, paged API, rejects the bad records, removes duplicates, labels each review by sentiment, and writes a clean JSON Lines file. The result is the kind of dataset you would use to evaluate or fine-tune a sentiment classifier.

```
$ uv run python p02_pipeline.py
Report(pages=24, fetched=1200, valid=1150, invalid=50, duplicates=20, stored=1130, retries=14)
```

Collecting and cleaning data like this is a large share of real AI engineering work, and it uses every lesson in Track 1 at once: Pydantic models, async with bounded concurrency, retries, pandas, and tests that need no network.

## The data source

`aicourse.reviews_api.FakeReviewAPI` stands in for a real web API. It is generated from a seed, so it needs no network and behaves identically on every run, but it misbehaves the way real services do.

```python
from aicourse.reviews_api import FakeReviewAPI, TransientError

api = FakeReviewAPI(latency=0.05)
page = await api.fetch_page(1)      # {"page": 1, "total_pages": 24, "items": [...]}
```

- Pages are numbered from 1. The first response tells you how many there are.
- A call sometimes raises `TransientError`. Calling again can succeed.
- Asking for a page that does not exist raises `ValueError`. Calling again cannot succeed.
- The records are dirty. Finding out how is part of the project: fetch a few pages and look, as lesson 1.9 taught.
- `api.calls` and `api.peak_in_flight` record how you used it, which your tests can assert on.

## Requirements

1. **Fetch every page concurrently**, with a configurable limit on calls in flight.
2. **Retry temporary failures** with exponential backoff, a bounded number of times. Do not retry permanent errors.
3. **Rate limit.** Space requests so you never start more than a configurable number per second.
4. **Validate** each record with a Pydantic model. A rating must be a whole number from 1 to 5, the text must not be blank, the date must parse. Repair what is safely repairable, such as a rating sent as `"4"` or text with stray whitespace, and reject the rest. Keep the reason for every reject.
5. **Remove duplicates** by review ID.
6. **Label** each review: ratings 4-5 are `positive`, 1-2 are `negative`, 3 is `neutral`.
7. **Store** the result as JSON Lines, sorted by ID.
8. **Report** how many pages and records were fetched, valid, invalid, duplicated and stored, and how many retries were needed. The numbers must reconcile: fetched = valid + invalid, and valid = stored + duplicates.
9. **Test offline**, with over 90% line coverage and no real waiting. Inject the sleep function.

## Getting started

Copy [starter/p02_pipeline_starter.py](starter/p02_pipeline_starter.py) into your repository as `p02_pipeline.py`.

The starter splits the work into four stages, each a function you can test alone: `fetch_all`, `validate`, `to_frame`, `store`. Keep that separation. The stages that touch the outside world (fetching, storing) are thin; the stages with logic (validating, cleaning) are pure functions of their input.

Suggested order:

1. Explore the data. Fetch two or three pages in a scratch script and inspect them with pandas.
2. Write `Review` and `validate`, with a parametrized test of good and bad records.
3. Write `to_frame` and `store`.
4. Write `fetch_all` without retries against `FakeReviewAPI(flaky=False)`. Assert on `api.peak_in_flight`.
5. Add retries. Test with a tiny fake `fetch_page` that fails twice.
6. Add the rate limiter, with an injected clock.
7. Run the whole pipeline and check that the report reconciles.

Measure coverage with:

```bash
uv run pytest --cov=p02_pipeline --cov-report=term-missing
```

## Done when

- The pipeline processes all 1,200 records and the report reconciles.
- No stored review has an out-of-range rating, blank text or a repeated ID.
- Concurrency and request rate are limited, and a test proves the concurrency limit.
- Tests pass offline in a few seconds with over 90% coverage.
- Your README explains each stage and one design decision you made.

## Rubric

| Area | Meets the bar | Exceeds it |
|---|---|---|
| Correctness | All nine requirements; the report reconciles | Output is byte-for-byte identical across runs |
| Robustness | Temporary failures retried; permanent ones surface immediately | One page failing permanently does not lose the others' data |
| Concurrency | A bounded number of calls in flight | Rate limiting and backoff tested with injected time |
| Data quality | Invalid records rejected with reasons | Rejects written to a separate file for inspection |
| Tests | Offline, over 90% coverage | Each stage tested alone, plus one end-to-end test |
| Design | Stages are separate functions | Stages with logic are pure; I/O is at the edges |

## Stretch goals

- Write rejects to `rejects.jsonl` with their reasons, and summarize the reasons with pandas.
- Make the pipeline resumable: if it is stopped, a second run fetches only the pages it has not stored.
- Replace `FakeReviewAPI` with a real public API of your choice, using `httpx.AsyncClient`. Keep the tests offline by passing a fake `fetch_page`.
- Classify the review text with `aicourse.llm` and compare the model's label with the rating-derived one. You have just built your first evaluation.

## Reference solution

[solution/p02_pipeline.py](solution/p02_pipeline.py), tested by [solution/test_p02_pipeline.py](solution/test_p02_pipeline.py) at 98% coverage. Open it after yours meets the bar. Compare how each of you tested the concurrency limit and the backoff without waiting.
