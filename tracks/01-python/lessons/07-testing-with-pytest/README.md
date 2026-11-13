# 1.7 Testing with pytest

**Time:** about 3 hours. **Prerequisites:** 1.3, 0.4.

**After this lesson you can:**

- Write tests with fixtures, parametrization and expected exceptions
- Control the file system, clock, environment and network from a test
- Test code that calls a language model, without calling one
- Read a coverage report and say what it does and does not tell you

## Why it matters

Every lesson in this course ships with tests, and you have been reading them since lesson 0.4. Now you write them. In AI systems tests carry extra weight because the model is the one component you cannot make deterministic, so everything around it must be: prompt construction, parsing, retries, tool dispatch, state handling. Those are ordinary code and get ordinary tests. Whether the model's *answers* are good is a different question with a different tool, evaluation, which Track 6 covers.

## Concept

### What a test is

A function whose name starts with `test_`, in a file whose name starts with `test_`, that fails by raising. pytest finds them, runs each one in isolation, and rewrites plain `assert` statements to show both sides when they fail.

```python
def test_slugify_basic():
    assert slugify("Hello, World!") == "hello-world"
```

Structure every test as arrange, act, assert. Test one behaviour per test and name the test after that behaviour, so a failure reads as a sentence: `test_summarize_does_not_call_the_model_for_empty_text`.

### The techniques

| Technique | What it is for |
|---|---|
| `@pytest.mark.parametrize` | The same check over many inputs; each case passes or fails separately |
| `pytest.raises(Error, match=...)` | Asserting that code fails, and how |
| `@pytest.fixture` | Shared setup, requested by naming it as a test argument |
| `tmp_path` | A fresh temporary folder per test, removed afterwards |
| `monkeypatch` | Replacing an attribute or environment variable for one test, restored automatically |
| `capsys` | Capturing what was printed |
| A fake object | Standing in for something slow, costly or random: a model, a database, an API |

### Seams: making code testable

A test cannot rely on the real clock, network, file system or model, because they are slow, change between runs, or cost money. Code is testable when each of those is reached through a **seam**: a point where a test can substitute something it controls. There are three ways to make one, in order of preference:

1. **Pass it in.** `summarize(llm, text)` takes the model as an argument, so a test passes a fake. This is dependency injection, and you have seen it in every lesson: `Timer(clock=...)`, `retry(sleep=...)`, `run(read, write)`.
2. **Isolate it in one small function** and replace that function with `monkeypatch`. The lesson's module wraps `datetime.date.today()` in `_today()` for this.
3. **Patch a third-party call** with `unittest.mock`. A last resort: such tests break when the implementation changes even though behaviour did not.

If something is hard to test, that is usually a design problem, and the fix is in the code, not in a cleverer test.

### Fakes for model calls

A fake implements the same interface as the real thing with simple, predictable behaviour. `MockLLM` is one. It lets you assert two different things:

- **What your code did with the reply**: scripted responses in, check the result.
- **What your code sent**: inspect `llm.calls`. In LLM code this matters more, because the prompt *is* the logic. A test that only checks the return value passes even if the prompt left out the document.

Also test the unhappy paths, which a real model produces rarely and unpredictably: truncated output, unexpected text, an error.

### What unit tests cannot tell you

A test with a fake proves your code handles a given reply correctly. It says nothing about whether a real model will produce good replies. Keep three layers separate:

| Layer | Question | Runs |
|---|---|---|
| Unit tests with fakes | Is my code correct? | Every commit; fast, free, deterministic |
| Evaluations (Track 6) | Are the model's outputs good enough? | On prompt or model changes; costs money |
| Live smoke tests | Does the real integration still work? | A handful, before release |

### Coverage

Coverage measures which lines ran during the tests.

```bash
uv run pytest tracks/01-python/lessons/07-testing-with-pytest --cov=summarizer --cov-report=term-missing
```

For this lesson it reports 98%, with one line missed: the body of `_today()`, the real clock that the tests deliberately replace. That is the right kind of gap. Coverage tells you what is *not* tested; it never tells you that covered code is tested well. A test with no assertions gives 100% coverage and proves nothing.

## Build it from scratch

[summarizer.py](summarizer.py) is a small module that summarizes a folder of text files into a dated report. It touches the file system, the clock, the environment and a model, so it needs every technique above.

[test_summarizer.py](test_summarizer.py) is the lesson. It is numbered to match the techniques; read it top to bottom. Three tests to study:

Freezing the clock through the seam:

```python
def test_report_name_uses_todays_date(monkeypatch):
    monkeypatch.setattr(summarizer, "_today", lambda: datetime.date(2026, 3, 9))
    assert report_name("Weekly Summary") == "weekly-summary-2026-03-09.md"
```

Asserting on what was sent to the model:

```python
llm = MockLLM(responses=["  A short summary.  "])
assert summarize(llm, "A long document...", max_words=12) == "A short summary."
assert "at most 12 words" in llm.calls[0]["messages"][0]["content"]
```

Proving a guard works by checking the model was never called:

```python
llm = MockLLM()
with pytest.raises(ValueError):
    summarize(llm, "   ")
assert llm.calls == []
```

The last test, `test_write_report_end_to_end`, is an integration test: real files in a temporary folder, a frozen clock, a fake model, and an assertion on the exact report contents.

## In production

- Run tests in CI on every push. This repository's workflow does `uv sync` then `uv run pytest`.
- Put shared fixtures in a `conftest.py`; pytest discovers it automatically.
- `pytest -k name` runs matching tests, `-x` stops at the first failure, `--lf` reruns only the last failures.
- For HTTP, `respx` (for httpx) and `responses` (for requests) fake the network; recorded-response tools such as `vcrpy` replay real responses.
- Mark slow or paid tests (`@pytest.mark.live`) and exclude them from the default run.
- Property-based testing with `hypothesis` generates inputs for you and is good at finding the edge case you did not think of.

## Pitfalls

- **Tests that call real services.** Slow, flaky, and they cost money. Symptom: the suite fails when the Wi-Fi does.
- **Asserting on exact model text** from a real model. It will differ next run.
- **Over-mocking.** A test that patches five internals checks that the code is written the way it is written. Prefer fakes at the boundary.
- **Tests that depend on each other or on order.** Each test must set up its own state; fixtures make this easy.
- **Testing only the happy path.** Most production bugs are in error handling.
- **Chasing a coverage number.** It rewards tests without assertions.
- **Not watching a test fail.** Write the test, break the code deliberately, and confirm the test catches it.

## Exercises

See [exercises.md](exercises.md). Solutions: [summarizer_solutions.py](summarizer_solutions.py) and its tests.

## Quiz

1. What does `monkeypatch` do when the test ends?
2. Why inspect `llm.calls` instead of only checking the return value?
3. What is a seam?
4. A function has 100% coverage. Is it well tested?
5. Which layer answers "is the model's output good?"

<details>
<summary>Answers</summary>

1. Restores everything it changed.
2. Because the prompt is the logic; a correct return value from a scripted fake does not show the right prompt was built.
3. A place where a test can substitute a controlled replacement for a real dependency.
4. Not necessarily. Coverage shows lines ran, not that results were checked.
5. Evaluation, not unit tests.

</details>

## Interview questions

1. **How do you test code that depends on an LLM?** Inject the client; unit-test logic with a fake, asserting on prompts sent and on handling of good, malformed and truncated replies; evaluate quality separately on a labelled set; keep a few live smoke tests out of the unit suite.
2. **Mock, stub or fake: what is the difference, and which do you prefer?** A stub returns canned answers; a mock also verifies calls; a fake is a working lightweight implementation. Prefer fakes at system boundaries because they survive refactoring.
3. **How would you test a function that uses the current time?** Inject a clock or isolate the call in a function and replace it; never sleep or depend on the real date.
4. **What makes a test flaky, and how do you fix it?** Time, randomness, network, shared state, ordering. Remove the nondeterminism through seams; do not add retries to the test.
5. **Is 100% coverage a good goal?** No. Use coverage to find untested code; judge tests by whether they would catch real bugs.
