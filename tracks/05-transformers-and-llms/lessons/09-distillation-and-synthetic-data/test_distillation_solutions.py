import pytest

pytest.importorskip("torch")       # the solutions module imports the lesson's PyTorch code

from distillation_solutions import distinct_ngrams, exact_duplicate_rate, filter_report  # noqa: E402


def test_distinct_ngrams_and_duplicates():
    assert distinct_ngrams(["a b c d"], 3) == 1.0
    assert distinct_ngrams(["a b c a b c"], 3) == pytest.approx(0.75)    # abc, bca, cab, abc
    assert distinct_ngrams(["a"], 3) == 0.0
    assert exact_duplicate_rate(["x", "x", "y", "z"]) == pytest.approx(0.25)


def test_filter_report():
    good = "mia the cat lived in a town. one day she found a red ball. she gave it to her friend the dog."
    report = filter_report([good, good.replace("she found", "he found"), good + " tom came."])
    assert report["kept"] == pytest.approx(1 / 3)
