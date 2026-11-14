import pytest

torch = pytest.importorskip("torch")

from preference_tuning import setup  # noqa: E402
from preference_tuning_solutions import annotator_agreement, kl_from_reference, preference_probability  # noqa: E402

HAPPY = "mia the cat lived in a town. one day she found a red ball. mia was very happy."
PROUD = "tom the dog lived in a farm. one day he found a old key. tom was very proud."


def test_preference_probability():
    assert preference_probability(1.0, 1.0) == 0.5
    assert preference_probability(2.0, 1.0) == pytest.approx(0.731, abs=1e-3)
    assert preference_probability(1.0, 2.0) == pytest.approx(1 - preference_probability(2.0, 1.0))


def test_annotator_agreement_matches_the_noise_rate():
    assert annotator_agreement([HAPPY, PROUD], n=4000, noise=0.1) == pytest.approx(0.82, abs=0.03)   # 0.9² + 0.1²
    assert annotator_agreement([HAPPY, PROUD], n=200, noise=0.0) == 1.0


def test_kl_of_a_model_from_itself_is_zero():
    base, tokenizer, _, _ = setup(steps=100, n_stories=300, vocab_size=350,
                                  config={"context": 64, "n_layer": 1, "n_head": 2, "d_model": 32})
    assert kl_from_reference(base, base, tokenizer, n=8) == pytest.approx(0.0, abs=1e-4)
