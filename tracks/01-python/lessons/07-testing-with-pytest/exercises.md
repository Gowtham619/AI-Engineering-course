# Exercises: 1.7 Testing with pytest

Solutions are in [summarizer_solutions.py](summarizer_solutions.py) and [test_summarizer_solutions.py](test_summarizer_solutions.py).

## 1. Find three bugs with tests

This function is meant to shorten text to at most `limit` words, adding `...` only when it actually cut something. It has three bugs.

```python
def truncate_words(text, limit):
    words = text.split(" ")
    if len(words) < limit:
        return text
    return " ".join(words[:limit]) + "..."
```

Do not fix it yet. First write tests that describe the correct behaviour until three of them fail, each for a different reason. Think about boundaries: exactly `limit` words, unusual whitespace, unusual limits. Then fix the function and watch them pass.

This is the working order of test-driven development: a failing test first, then the fix.

## 2. Test a classifier you have not written yet

Write the tests first, then the function. `classify_sentiment(llm, text)` asks the model for one word and returns `"positive"`, `"negative"` or `"neutral"`. Decide and test:

- What does it return when the model says `"  Negative.\n"`?
- What happens when the model says `"I think it is mostly positive"`?
- What exactly is sent to the model?

Use `MockLLM(responses=[...])` and `@pytest.mark.parametrize`.

## 3. Mutation testing by hand

Pick three lines in `summarizer.py` and break each one in turn: change `<=` to `<`, delete a `strip()`, remove a `raise`. Run the tests after each change. Does a test fail every time? If one of your changes survives, write the missing test. Restore the file afterwards.

## 4. Remove a seam and feel the difference

Rewrite `report_name` to call `datetime.date.today()` directly, and try to keep `test_report_name_uses_todays_date` working. What do you have to do, and what does that tell you about the original design?

<details>
<summary>Answer</summary>

`datetime.date` is implemented in C and its attributes cannot be replaced, so `monkeypatch.setattr(datetime.date, "today", ...)` fails. You would have to replace the whole `datetime` name inside the module with a fake class, or add a third-party time-freezing library. The one-line `_today()` function avoids all of that. Passing the date in as a parameter would be simpler still.

</details>

## 5. Stretch: a conftest fixture

Create a `conftest.py` in a scratch folder with a fixture `llm` that returns a fresh `MockLLM`, and a second fixture `scripted_llm` that is a factory: `scripted_llm("a", "b")` returns a mock that will reply `"a"` then `"b"`. Rewrite two of the lesson's tests to use them. When does a fixture make tests clearer, and when does it hide what the test is doing?
