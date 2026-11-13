import pytest

from aicourse.llm import MockLLM
from summarizer_solutions import classify_sentiment, truncate_words


# Each of the first three tests fails against the buggy version in exercises.md.
def test_text_with_exactly_limit_words_is_unchanged():
    assert truncate_words("one two three", 3) == "one two three"


def test_repeated_whitespace_is_not_counted_as_words():
    assert truncate_words("one  two\nthree four", 3) == "one two three..."


@pytest.mark.parametrize("limit", [0, -1])
def test_non_positive_limit_is_rejected(limit):
    with pytest.raises(ValueError):
        truncate_words("one two", limit)


def test_truncation_and_short_text():
    assert truncate_words("one two three four", 2) == "one two..."
    assert truncate_words("one", 5) == "one"
    assert truncate_words("", 5) == ""


@pytest.mark.parametrize("raw, expected", [
    ("positive", "positive"),
    ("  Negative.\n", "negative"),
    ("NEUTRAL", "neutral"),
])
def test_classify_sentiment_normalizes_model_output(raw, expected):
    assert classify_sentiment(MockLLM(responses=[raw]), "some text") == expected


def test_classify_sentiment_rejects_anything_else():
    with pytest.raises(ValueError, match="unexpected model output"):
        classify_sentiment(MockLLM(responses=["I think it is mostly positive"]), "some text")


def test_classify_sentiment_sends_text_and_instructions():
    llm = MockLLM(responses=["neutral"])
    classify_sentiment(llm, "The parcel arrived.")
    assert "The parcel arrived." in llm.calls[0]["messages"][0]["content"]
    assert "exactly one word" in llm.calls[0]["system"]
