"""Lesson 2.8: dynamic programming, from memoized recursion to tables."""
from __future__ import annotations

from collections.abc import Hashable, Sequence
from functools import cache


# --- The idea: overlapping subproblems ----------------------------------------------

def fib_memo(n: int) -> int:
    """Top-down: write the recursion, cache the answers."""
    @cache
    def fib(k: int) -> int:
        return k if k < 2 else fib(k - 1) + fib(k - 2)

    return fib(n)


def fib_table(n: int) -> int:
    """Bottom-up: solve the smallest subproblems first. Only the last two are
    ever needed, so the table shrinks to two variables."""
    previous, current = 0, 1
    for _ in range(n):
        previous, current = current, previous + current
    return previous


def count_step_sequences(n: int, steps: Sequence[int] = (1, 2)) -> int:
    """Ways to climb n stairs taking 1 or 2 at a time.

    ways[i] = sum of ways[i - s] for each allowed step s: to stand on stair i
    you must have come from one of those stairs.
    """
    ways = [1] + [0] * n
    for i in range(1, n + 1):
        ways[i] = sum(ways[i - s] for s in steps if s <= i)
    return ways[n]


def min_coins(coins: Sequence[int], amount: int) -> int | None:
    """Fewest coins that add up to amount, or None if impossible.

    best[a] = 1 + the smallest best[a - coin]. Greedy (take the largest coin)
    is wrong in general: with coins 1, 3, 4 and amount 6 it gives 4 + 1 + 1.
    """
    INF = float("inf")
    best: list[float] = [0] + [INF] * amount
    for a in range(1, amount + 1):
        for coin in coins:
            if coin <= a and best[a - coin] + 1 < best[a]:
                best[a] = best[a - coin] + 1
    return None if best[amount] == INF else int(best[amount])


# --- Two-sequence problems: a table indexed by a prefix of each -----------------------

def edit_distance(a: Sequence[Hashable], b: Sequence[Hashable]) -> int:
    """Fewest insertions, deletions and substitutions to turn a into b.

    d[i][j] is the distance between the first i items of a and the first j
    of b. Works on strings (characters) and on lists of words.
    """
    rows, cols = len(a) + 1, len(b) + 1
    d = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        d[i][0] = i  # delete everything
    for j in range(cols):
        d[0][j] = j  # insert everything
    for i in range(1, rows):
        for j in range(1, cols):
            if a[i - 1] == b[j - 1]:
                d[i][j] = d[i - 1][j - 1]            # last items match: free
            else:
                d[i][j] = 1 + min(d[i - 1][j],        # delete from a
                                  d[i][j - 1],        # insert into a
                                  d[i - 1][j - 1])    # substitute
    return d[-1][-1]


def longest_common_subsequence(a: Sequence[Hashable], b: Sequence[Hashable]) -> list:
    """The longest sequence that appears in both, in order, not necessarily adjacent.

    Fill the table of lengths, then walk back from the corner to recover the
    actual subsequence.
    """
    rows, cols = len(a) + 1, len(b) + 1
    length = [[0] * cols for _ in range(rows)]
    for i in range(1, rows):
        for j in range(1, cols):
            if a[i - 1] == b[j - 1]:
                length[i][j] = length[i - 1][j - 1] + 1
            else:
                length[i][j] = max(length[i - 1][j], length[i][j - 1])

    result = []
    i, j = len(a), len(b)
    while i and j:
        if a[i - 1] == b[j - 1]:
            result.append(a[i - 1])
            i, j = i - 1, j - 1
        elif length[i - 1][j] >= length[i][j - 1]:
            i -= 1
        else:
            j -= 1
    return result[::-1]


# --- Choosing a subset under a budget ---------------------------------------------------

def knapsack(items: Sequence[tuple[int, float]], budget: int) -> tuple[float, list[int]]:
    """Pick items, each (cost, value), to maximize value within the budget.

    Returns (best value, indices of the chosen items). best[i][b] is the best
    value using the first i items with budget b: either skip item i or take it.
    In RAG this is "which chunks fit in the context window".
    """
    n = len(items)
    best = [[0.0] * (budget + 1) for _ in range(n + 1)]
    for i, (cost, value) in enumerate(items, start=1):
        for b in range(budget + 1):
            best[i][b] = best[i - 1][b]                               # skip
            if cost <= b and best[i - 1][b - cost] + value > best[i][b]:
                best[i][b] = best[i - 1][b - cost] + value            # take
    chosen = []
    b = budget
    for i in range(n, 0, -1):
        if best[i][b] != best[i - 1][b]:  # item i - 1 was taken
            chosen.append(i - 1)
            b -= items[i - 1][0]
    return best[n][budget], chosen[::-1]


# --- The most likely path through a sequence of hidden states ----------------------------

def viterbi(observations: Sequence[str], states: Sequence[str],
            start: dict[str, float], transition: dict[str, dict[str, float]],
            emission: dict[str, dict[str, float]]) -> tuple[float, list[str]]:
    """The most probable sequence of hidden states for the observations.

    best[t][s] is the probability of the likeliest path that ends in state s
    at time t. Each step keeps only the best way into each state, which turns
    an exponential number of paths into states * states work per step.
    """
    best = [{s: start[s] * emission[s][observations[0]] for s in states}]
    came_from: list[dict[str, str]] = [{}]
    for observation in observations[1:]:
        scores, pointers = {}, {}
        for s in states:
            previous = max(states, key=lambda p: best[-1][p] * transition[p][s])
            scores[s] = best[-1][previous] * transition[previous][s] * emission[s][observation]
            pointers[s] = previous
        best.append(scores)
        came_from.append(pointers)

    last = max(states, key=lambda s: best[-1][s])
    path = [last]
    for pointers in reversed(came_from[1:]):
        path.append(pointers[path[-1]])
    return best[-1][last], path[::-1]
