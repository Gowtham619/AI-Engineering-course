"""Solutions to the coding exercises for lesson 2.10."""
from __future__ import annotations

import numpy as np

from ann_structures import IVFIndex, NSWIndex, evaluate


def ivf_sweep(data: np.ndarray, queries: np.ndarray, n_lists: int,
              nprobes: list[int]) -> list[tuple[int, float, float]]:
    """Exercise 1: (nprobe, recall, fraction scanned) for each setting, on one index."""
    index = IVFIndex(data, n_lists=n_lists)
    return [(nprobe, *evaluate(index, data, queries, nprobe=nprobe)) for nprobe in nprobes]


def cheapest_setting(sweep: list[tuple[int, float, float]], target_recall: float) -> int | None:
    """Exercise 2: the setting that reaches the target recall while scanning least."""
    good = [(scanned, setting) for setting, recall, scanned in sweep if recall >= target_recall]
    return min(good)[1] if good else None


def nsw_sweep(data: np.ndarray, queries: np.ndarray, efs: list[int],
              m: int = 8) -> list[tuple[int, float, float]]:
    """Exercise 3: (ef, recall, fraction scanned) for each search width."""
    index = NSWIndex(data, m=m)
    return [(ef, *evaluate(index, data, queries, ef=ef)) for ef in efs]


def filtered_search(index: IVFIndex, query: np.ndarray, k: int, allowed: set[int],
                    nprobe: int) -> list[int]:
    """Exercise 4: nearest neighbours restricted to an allowed set of IDs.

    Post-filtering: ask for more results than needed, then drop the ones that
    are not allowed. Widen the request until k survive or everything has been
    asked for.
    """
    fetch = k
    while True:
        found = [doc_id for doc_id in index.query(query, fetch, nprobe=nprobe)
                 if doc_id in allowed]
        if len(found) >= k or fetch >= len(index.data):
            return found[:k]
        fetch *= 4
