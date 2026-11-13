"""Solutions to the coding exercises for lesson 3.5."""
from __future__ import annotations

import random

from probability_basics import bayes


def monty_hall(switch: bool, trials: int, seed: int = 0) -> float:
    """Exercise 1: the win rate when always switching or always staying."""
    rng = random.Random(seed)
    wins = 0
    for _ in range(trials):
        car, choice = rng.randrange(3), rng.randrange(3)
        # The host opens a door that is neither the choice nor the car.
        opened = next(d for d in range(3) if d != choice and d != car)
        if switch:
            choice = next(d for d in range(3) if d != choice and d != opened)
        wins += choice == car
    return wins / trials


def repeated_tests(prior: float, true_positive_rate: float, false_positive_rate: float,
                   positives: int) -> float:
    """Exercise 2: belief after several independent positive results.

    Yesterday's posterior is today's prior.
    """
    belief = prior
    for _ in range(positives):
        belief = bayes(belief, true_positive_rate, false_positive_rate)
    return belief


def pipeline_success(step_success: float, steps: int) -> float:
    """Exercise 3: probability that every one of `steps` independent steps succeeds."""
    return step_success ** steps


def expected_attempts(success: float) -> float:
    """Exercise 4: average number of tries until the first success (geometric distribution)."""
    return 1 / success


def expected_cost(success: float, cost_per_attempt: float, max_attempts: int) -> float:
    """Exercise 4: average cost of retrying until success, giving up after max_attempts.

    Attempt k happens only if the first k - 1 attempts all failed.
    """
    return sum(cost_per_attempt * (1 - success) ** (k - 1) for k in range(1, max_attempts + 1))


def at_least_one(p: float, n: int) -> float:
    """Exercise 5: probability an event with chance p happens at least once in n independent tries."""
    return 1 - (1 - p) ** n
