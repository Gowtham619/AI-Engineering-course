"""Lesson 5.12: an evaluation harness, and the ways evaluations mislead.

    uv run python tracks/05-transformers-and-llms/lessons/12-llm-evaluation/eval_harness.py

Plain Python. The "systems" under test are small functions with known
behaviour, so that every number the harness reports can be checked against
what we know to be true. The judge uses aicourse.llm, offline by default.
"""
from __future__ import annotations

import math
import random
import re
import string
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from aicourse.llm import LLM, LLMError
from aicourse.tinytext import CHARACTERS, OBJECTS, PLACES, generate_stories

# --- Test cases --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Case:
    id: str
    question: str
    answer: str
    tags: tuple[str, ...] = ()


def make_cases(n_stories: int = 300, seed: int = 7) -> list[Case]:
    """Reading-comprehension questions about generated stories, tagged by question type."""
    rng = random.Random(seed)
    cases = []
    for i, story in enumerate(generate_stories(n_stories, seed).strip().split("\n")):
        context = ". ".join(story.split(". ")[:2]) + "."
        words = context.replace(".", " ").split()
        name = next(w for w in words if w in {c[0] for c in CHARACTERS})
        thing = next((w for w in words if w in OBJECTS), None)
        place = next((w for w in words if w in PLACES), None)
        options = [("who", f"who is the story about?", name)]
        if thing:
            options.append(("what", f"what did {name} find?", thing))
        if place:
            options.append(("where", f"where does {name} live?", place))
        kind, question, answer = rng.choice(options)
        cases.append(Case(f"q{i:03d}", f"{context}\nquestion: {question}", answer, (kind,)))
    return cases


# --- Metrics -------------------------------------------------------------------------------------------------

ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize(text: str) -> str:
    """Lower-case, drop punctuation and articles, collapse spaces. The SQuAD convention."""
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(ARTICLES.sub(" ", text).split())


def exact_match(prediction: str, answer: str) -> float:
    return float(normalize(prediction) == normalize(answer))


def token_f1(prediction: str, answer: str) -> float:
    """Harmonic mean of precision and recall over shared words."""
    p, a = normalize(prediction).split(), normalize(answer).split()
    common = sum((Counter(p) & Counter(a)).values())
    if not p or not a or not common:
        return float(p == a)
    precision, recall = common / len(p), common / len(a)
    return 2 * precision * recall / (precision + recall)


def contains_answer(prediction: str, answer: str) -> float:
    """Lenient: the answer appears as a whole word anywhere in the prediction."""
    return float(f" {normalize(answer)} " in f" {normalize(prediction)} ")


METRICS: dict[str, Callable[[str, str], float]] = {"exact": exact_match, "f1": token_f1, "contains": contains_answer}


# --- Statistics ------------------------------------------------------------------------------------------------

def wilson_interval(successes: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """A 95% interval for a proportion that behaves well near 0 and 1, unlike p ± 1.96 sqrt(p(1-p)/n)."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def paired_difference(a: list[float], b: list[float], n_resamples: int = 5000, seed: int = 0):
    """Mean of b - a over the same cases, with a 95% bootstrap interval. Resampling *cases*,
    not systems, keeps each case's difficulty paired, which is what makes the test sensitive."""
    rng = random.Random(seed)
    diffs = [y - x for x, y in zip(a, b)]
    n = len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(n_resamples))
    return sum(diffs) / n, (means[int(0.025 * n_resamples)], means[int(0.975 * n_resamples) - 1])


def mcnemar_p_value(a: list[bool], b: list[bool]) -> float:
    """Exact two-sided McNemar test: only the cases where the systems disagree carry information."""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n, k = only_a + only_b, min(only_a, only_b)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


# --- The harness ------------------------------------------------------------------------------------------------

@dataclass
class Report:
    system: str
    predictions: dict[str, str]
    scores: dict[str, dict[str, float]]              # metric -> case id -> score
    tags: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def mean(self, metric: str, tag: str | None = None) -> float:
        ids = [i for i in self.scores[metric] if tag is None or tag in self.tags[i]]
        return sum(self.scores[metric][i] for i in ids) / len(ids)

    def interval(self, metric: str) -> tuple[float, float]:
        values = list(self.scores[metric].values())
        return wilson_interval(sum(values), len(values))

    def failures(self, metric: str = "exact", limit: int = 5) -> list[tuple[str, str]]:
        return [(i, self.predictions[i]) for i, s in self.scores[metric].items() if s < 1][:limit]


def run_eval(name: str, system: Callable[[str], str], cases: list[Case],
             metrics: dict[str, Callable[[str, str], float]] = METRICS) -> Report:
    """Run a system on every case and score it with every metric. A system that raises gets an empty answer:
    a crash is a wrong answer, not a reason to drop the case."""
    predictions = {}
    for case in cases:
        try:
            predictions[case.id] = system(case.question)
        except Exception:                                    # noqa: BLE001 - any failure counts as wrong
            predictions[case.id] = ""
    scores = {m: {c.id: fn(predictions[c.id], c.answer) for c in cases} for m, fn in metrics.items()}
    return Report(name, predictions, scores, {c.id: c.tags for c in cases})


# --- Systems under test ----------------------------------------------------------------------------------------------

def _facts(question: str) -> tuple[str, str]:
    context, q = question.split("\nquestion: ")
    return context, q


def careful_system(question: str) -> str:
    """Answers with one word. Right on who and what; on where, confuses the place with the animal
    one time in four (decided by a hash, so it is deterministic)."""
    context, q = _facts(question)
    words = context.replace(".", " ").split()
    if q.startswith("who"):
        return next(w for w in words if w in {c[0] for c in CHARACTERS})
    if q.startswith("what"):
        return next(w for w in words if w in OBJECTS)
    if sum(map(ord, context)) % 4 == 0:
        return words[words.index("the") + 1] if "the" in words else "unknown"
    return next(w for w in words if w in PLACES)


def chatty_system(question: str) -> str:
    """Knows exactly what careful_system knows, and says it in a sentence."""
    return f"Based on the story, the answer is {careful_system(question)}."


def make_memorizer(training_cases: list[Case], fallback: Callable[[str], str]) -> Callable[[str], str]:
    """A system that has seen some test questions during training and recalls their answers."""
    memory = {case.question: case.answer for case in training_cases}
    return lambda question: memory.get(question, fallback(question))


def weak_system(question: str) -> str:
    """Always names the character, whatever is asked."""
    context, _ = _facts(question)
    return next(w for w in context.replace(".", " ").split() if w in {c[0] for c in CHARACTERS})


# --- Contamination ------------------------------------------------------------------------------------------------

def ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    words = normalize(text).split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def contaminated(cases: list[Case], training_text: str, n: int = 13, threshold: float = 0.5) -> set[str]:
    """IDs of cases whose question shares at least `threshold` of its n-grams with the training text."""
    seen = ngrams(training_text, n)
    flagged = set()
    for case in cases:
        grams = ngrams(case.question, n)
        if grams and len(grams & seen) / len(grams) >= threshold:
            flagged.add(case.id)
    return flagged


# --- A model as judge ------------------------------------------------------------------------------------------------

JUDGE_PROMPT = """You are grading an answer to a reading-comprehension question.

{question}
reference answer: {answer}
answer to grade: {prediction}

Is the answer to grade correct? It may be worded differently from the reference.
Reply with one line: "VERDICT: CORRECT" or "VERDICT: INCORRECT"."""

VERDICT = re.compile(r"VERDICT:\s*(CORRECT|INCORRECT)", re.IGNORECASE)


def llm_judge(llm: LLM, question: str, answer: str, prediction: str) -> float | None:
    """1.0 or 0.0 from a model's verdict, or None if the reply cannot be parsed. Never guess a missing verdict."""
    try:
        reply = llm.complete([{"role": "user", "content": JUDGE_PROMPT.format(
            question=question, answer=answer, prediction=prediction)}], max_tokens=50)
    except LLMError:
        return None
    match = VERDICT.search(reply.text)
    return None if match is None else float(match.group(1).upper() == "CORRECT")


def cohens_kappa(a: list[int], b: list[int]) -> float:
    """Agreement between two raters beyond what chance would give. 1 is perfect, 0 is chance."""
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    labels = set(a) | set(b)
    expected = sum((a.count(k) / n) * (b.count(k) / n) for k in labels)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def biased_pairwise_judge(question: str, first: str, second: str, answer: str, rng: random.Random) -> int:
    """A simulated judge choosing the better of two answers: returns 0 for first, 1 for second.

    When exactly one answer contains the reference it usually picks that one.
    Otherwise it picks the longer one, and if they are the same length, prefers
    whichever came first. All three tendencies are documented in real model judges.
    """
    right = [contains_answer(first, answer), contains_answer(second, answer)]
    if right[0] != right[1] and rng.random() < 0.9:
        return 0 if right[0] else 1
    if len(first) != len(second) and rng.random() < 0.8:
        return 0 if len(first) > len(second) else 1
    return 0 if rng.random() < 0.7 else 1


def position_consistency(judge, pairs: list[tuple[str, str, str, str]], seed: int = 0) -> float:
    """Share of pairs on which the judge picks the same answer when the order is swapped."""
    rng = random.Random(seed)
    same = 0
    for question, x, y, answer in pairs:
        forward = judge(question, x, y, answer, rng)
        backward = judge(question, y, x, answer, rng)
        same += forward == 1 - backward
    return same / len(pairs)


if __name__ == "__main__":
    cases = make_cases()
    print(f"{len(cases)} cases: " + ", ".join(f"{k} {v}" for k, v in Counter(c.tags[0] for c in cases).items()))

    reports = [run_eval(name, fn, cases) for name, fn in
               (("careful", careful_system), ("chatty", chatty_system), ("weak", weak_system))]
    print(f"\n{'system':10} {'exact':>7} {'f1':>7} {'contains':>9}   exact by question type")
    for r in reports:
        by_type = "  ".join(f"{t} {r.mean('exact', t):.0%}" for t in ("who", "what", "where"))
        print(f"{r.system:10} {r.mean('exact'):>7.1%} {r.mean('f1'):>7.1%} {r.mean('contains'):>9.1%}   {by_type}")
    low, high = reports[0].interval("exact")
    print(f"careful exact match {reports[0].mean('exact'):.1%}, 95% interval {low:.1%} to {high:.1%}")

    # Two systems whose true accuracies are 80% and 83%, evaluated on 200 shared questions, many times over.
    rng = random.Random(0)
    worse_looks_better = significant = 0
    for trial in range(1000):
        difficulty = [rng.random() for _ in range(200)]
        a = [d < 0.80 for d in difficulty]                         # shared difficulty: what B gets right,
        b = [d < 0.83 if rng.random() < 0.9 else rng.random() < 0.83 for d in difficulty]   # A mostly does too
        worse_looks_better += sum(b) < sum(a)
        significant += mcnemar_p_value(a, b) < 0.05
    print(f"\ntrue accuracies 80% vs 83%, 200 questions, 1,000 repeats: the better system scored lower "
          f"{worse_looks_better / 10:.1f}% of the time; a significant difference was found {significant / 10:.1f}% of the time")

    careful, weak = reports[0], reports[2]
    mean, (low, high) = paired_difference(list(weak.scores["exact"].values()), list(careful.scores["exact"].values()))
    print(f"careful minus weak: {mean:+.1%} (95% interval {low:+.1%} to {high:+.1%}), McNemar p = "
          f"{mcnemar_p_value([s == 1 for s in weak.scores['exact'].values()], [s == 1 for s in careful.scores['exact'].values()]):.2g}")

    leaked = cases[:60]
    training_text = "\n".join(c.question for c in leaked) + "\n" + generate_stories(500, seed=99)
    memorizer = run_eval("memorizer", make_memorizer(leaked, weak_system), cases)
    leaked_ids = {c.id for c in leaked}
    print("\ncontamination check, 60 of 300 questions leaked into the training text:")
    for n in (8, 13, 20):
        found = contaminated(cases, training_text, n)
        print(f"  {n:>2}-word overlap: flags {len(found):>3}, of which leaked {len(found & leaked_ids):>2}, "
              f"false alarms {len(found - leaked_ids)}")
    flagged = contaminated(cases, training_text, 13)
    clean = [c.id for c in cases if c.id not in flagged]
    print(f"memorizer: exact {memorizer.mean('exact'):.1%} on all cases, "
          f"{sum(memorizer.scores['exact'][i] for i in clean) / len(clean):.1%} on the clean ones")

    rng = random.Random(1)
    human, judged = [], []
    for case in cases[:200]:
        prediction = chatty_system(case.question)
        human.append(int(contains_answer(prediction, case.answer)))
        judged.append(int(rng.random() < 0.92) if human[-1] else int(rng.random() < 0.15))
    agreement = sum(h == j for h, j in zip(human, judged)) / len(human)
    print(f"\na judge that agrees with people {agreement:.0%} of the time has kappa {cohens_kappa(human, judged):.2f}")

    pairs = [(c.question, careful_system(c.question), chatty_system(c.question), c.answer) for c in cases]
    print(f"pairwise judge, careful vs chatty (equally correct): picks chatty "
          f"{sum(biased_pairwise_judge(q, x, y, a, random.Random(i)) for i, (q, x, y, a) in enumerate(pairs)) / len(pairs):.0%} "
          f"of the time; same choice after swapping order {position_consistency(biased_pairwise_judge, pairs):.0%}")
    same_length = [(c.question, careful_system(c.question), careful_system(c.question).upper(), c.answer) for c in cases]
    print(f"on identical-length answers, same choice after swapping: "
          f"{position_consistency(biased_pairwise_judge, same_length):.0%}")
