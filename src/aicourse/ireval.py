"""Retrieval evaluation metrics, built in lesson 7.1 and used by every later search lesson.

A *run* maps each query ID to a ranked list of document IDs, best first.
*Qrels* (relevance judgements) map each query ID to {doc ID: grade}, where a
grade of 0 or an absent document means not relevant.

    from aicourse.ireval import evaluate
    evaluate(run, qrels, k=10)   # {"ndcg@10": ..., "recall@10": ..., "mrr@10": ..., ...}
"""
from __future__ import annotations

import math
from collections.abc import Sequence

Run = dict[str, list[str]]
Qrels = dict[str, dict[str, int]]


def precision_at_k(ranked: Sequence[str], relevant: dict[str, int], k: int) -> float:
    """Share of the top k that is relevant (grade above 0)."""
    return sum(relevant.get(d, 0) > 0 for d in ranked[:k]) / k


def recall_at_k(ranked: Sequence[str], relevant: dict[str, int], k: int, min_grade: int = 1) -> float:
    """Share of the relevant documents (at least `min_grade`) that appear in the top k."""
    wanted = {d for d, g in relevant.items() if g >= min_grade}
    if not wanted:
        return 0.0
    return len(wanted & set(ranked[:k])) / len(wanted)


def reciprocal_rank(ranked: Sequence[str], relevant: dict[str, int], k: int, min_grade: int = 1) -> float:
    """1 / rank of the first relevant document within the top k, or 0."""
    for i, d in enumerate(ranked[:k], start=1):
        if relevant.get(d, 0) >= min_grade:
            return 1 / i
    return 0.0


def dcg(grades: Sequence[int]) -> float:
    """Discounted cumulative gain with exponential gain: sum of (2^grade - 1) / log2(rank + 1)."""
    return sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(grades, start=1))


def ndcg_at_k(ranked: Sequence[str], relevant: dict[str, int], k: int) -> float:
    """DCG of the ranking divided by the DCG of the best possible ranking. 1 is perfect."""
    ideal = dcg(sorted(relevant.values(), reverse=True)[:k])
    return dcg([relevant.get(d, 0) for d in ranked[:k]]) / ideal if ideal else 0.0


def average_precision(ranked: Sequence[str], relevant: dict[str, int], k: int) -> float:
    """Mean of precision at each rank where a relevant document appears, over all relevant documents."""
    wanted = {d for d, g in relevant.items() if g > 0}
    hits, total = 0, 0.0
    for i, d in enumerate(ranked[:k], start=1):
        if d in wanted:
            hits += 1
            total += hits / i
    return total / len(wanted) if wanted else 0.0


def per_query(run: Run, qrels: Qrels, k: int = 10) -> dict[str, dict[str, float]]:
    """Every metric for every judged query. A query missing from the run scores 0 on everything."""
    out = {}
    for qid, relevant in qrels.items():
        ranked = run.get(qid, [])
        out[qid] = {f"ndcg@{k}": ndcg_at_k(ranked, relevant, k),
                    f"recall@{k}": recall_at_k(ranked, relevant, k),
                    f"answer_recall@{k}": recall_at_k(ranked, relevant, k, min_grade=2),
                    f"mrr@{k}": reciprocal_rank(ranked, relevant, k, min_grade=2),
                    f"p@{k}": precision_at_k(ranked, relevant, k),
                    f"map@{k}": average_precision(ranked, relevant, k)}
    return out


def evaluate(run: Run, qrels: Qrels, k: int = 10, query_ids: Sequence[str] | None = None) -> dict[str, float]:
    """Mean of each metric over the judged queries (or over `query_ids`)."""
    scores = per_query(run, {q: qrels[q] for q in (query_ids or qrels)}, k)
    names = next(iter(scores.values())).keys()
    return {name: sum(s[name] for s in scores.values()) / len(scores) for name in names}


def write_trec_run(run: Run, path, tag: str = "run", scores: dict[str, list[float]] | None = None) -> None:
    """The TREC run format used by standard tools: `qid Q0 docid rank score tag`."""
    with open(path, "w") as f:
        for qid, docs in run.items():
            for rank, doc in enumerate(docs, start=1):
                score = scores[qid][rank - 1] if scores else -rank
                f.write(f"{qid} Q0 {doc} {rank} {score:.6f} {tag}\n")


def read_trec_run(path) -> Run:
    run: Run = {}
    with open(path) as f:
        for line in f:
            qid, _, doc, rank, _, _ = line.split()
            run.setdefault(qid, []).append((int(rank), doc))
    return {q: [d for _, d in sorted(pairs)] for q, pairs in run.items()}


def write_qrels(qrels: Qrels, path) -> None:
    with open(path, "w") as f:
        for qid, judged in qrels.items():
            for doc, grade in judged.items():
                f.write(f"{qid} 0 {doc} {grade}\n")


def read_qrels(path) -> Qrels:
    qrels: Qrels = {}
    with open(path) as f:
        for line in f:
            qid, _, doc, grade = line.split()
            qrels.setdefault(qid, {})[doc] = int(grade)
    return qrels
