import pytest

from probability_basics import (NaiveBayes, bayes, conditional, estimate_probability, expectation,
                                independent, is_distribution, marginal, variance)

DIE = {face: 1 / 6 for face in range(1, 7)}


def test_distribution_expectation_and_variance():
    assert is_distribution(DIE)
    assert not is_distribution({"a": 0.5, "b": 0.6}) and not is_distribution({"a": 1.2, "b": -0.2})
    assert expectation(DIE) == pytest.approx(3.5)
    assert variance(DIE) == pytest.approx(35 / 12)
    assert variance({7: 1.0}) == 0     # a certain outcome does not vary


def test_simulation_approaches_the_true_probability():
    two_sixes = lambda rng: rng.randint(1, 6) == 6 and rng.randint(1, 6) == 6
    rough = estimate_probability(two_sixes, 300)
    fine = estimate_probability(two_sixes, 200_000)
    assert fine == pytest.approx(1 / 36, abs=0.002)
    assert abs(fine - 1 / 36) < abs(rough - 1 / 36) + 0.01   # more trials, closer (law of large numbers)


# Weather and whether the bus is late.
JOINT = {("rain", "late"): 0.20, ("rain", "on time"): 0.10,
         ("dry", "late"): 0.10, ("dry", "on time"): 0.60}


def test_marginal_and_conditional():
    assert is_distribution(JOINT)
    assert marginal(JOINT, 0) == pytest.approx({"rain": 0.30, "dry": 0.70})
    assert marginal(JOINT, 1) == pytest.approx({"late": 0.30, "on time": 0.70})
    given_rain = conditional(JOINT, 0, "rain")
    assert given_rain == pytest.approx({"late": 2 / 3, "on time": 1 / 3})
    assert conditional(JOINT, 1, "late") == pytest.approx({"rain": 2 / 3, "dry": 1 / 3})


def test_independence():
    assert not independent(JOINT)     # rain changes the chance of being late
    coins = {(a, b): 0.25 for a in "HT" for b in "HT"}
    assert independent(coins)


def test_bayes_base_rate_example():
    # A condition affecting 1% of people; a test that catches 90% of cases
    # and wrongly flags 5% of healthy people.
    assert bayes(prior=0.01, true_positive_rate=0.90, false_positive_rate=0.05) == pytest.approx(
        0.1538, abs=1e-4)
    assert bayes(0.5, 0.90, 0.05) == pytest.approx(0.947, abs=1e-3)   # a higher prior changes everything
    assert bayes(0.01, 0.9, 0.9) == pytest.approx(0.01)               # an uninformative test changes nothing


def test_bayes_agrees_with_the_joint_table():
    posterior = bayes(prior=0.30, true_positive_rate=2 / 3, false_positive_rate=1 / 7)
    assert posterior == pytest.approx(conditional(JOINT, 1, "late")["rain"])


@pytest.fixture
def classifier():
    texts = ["win a free prize now", "free money click now", "claim your free prize",
             "meeting at noon tomorrow", "lunch tomorrow at noon", "notes from the meeting",
             "project meeting notes attached"]
    labels = ["spam"] * 3 + ["ham"] * 4
    return NaiveBayes().fit(texts, labels)


def test_naive_bayes_classifies(classifier):
    assert classifier.predict("free prize") == "spam"
    assert classifier.predict("meeting notes") == "ham"
    probabilities = classifier.predict_proba("free prize now")
    assert is_distribution(probabilities) and probabilities["spam"] > 0.9


def test_naive_bayes_falls_back_to_the_prior_for_unknown_words(classifier):
    probabilities = classifier.predict_proba("zebra xylophone")
    assert probabilities == pytest.approx({"spam": 3 / 7, "ham": 4 / 7})


def test_smoothing_keeps_one_unseen_word_from_vetoing_a_class(classifier):
    # "meeting" never appears in spam. Without smoothing, P(spam) would be exactly 0.
    probabilities = classifier.predict_proba("free free free prize meeting")
    assert probabilities["spam"] > 0.5
