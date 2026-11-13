"""Lesson 2.10: three ways to find nearest neighbours without checking every vector.

    uv run python tracks/02-dsa/lessons/10-approximate-nearest-neighbour-structures/ann_structures.py

Simplified teaching versions of the structures inside vector databases:
locality-sensitive hashing (LSH), an inverted file index (IVF) and a navigable
small-world graph (the base layer of HNSW).
"""
from __future__ import annotations

import heapq
from collections import defaultdict

import numpy as np


def make_clustered_data(n: int, dim: int, clusters: int, seed: int = 0) -> np.ndarray:
    """Unit-length vectors in clumps, the way real embeddings are: (n, dim)."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(clusters, dim))
    points = centres[rng.integers(clusters, size=n)] + 0.35 * rng.normal(size=(n, dim))
    return points / np.linalg.norm(points, axis=1, keepdims=True)


def distances(query: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance from query to each row of vectors."""
    diff = vectors - query
    return np.einsum("ij,ij->i", diff, diff)


def exact_knn(data: np.ndarray, query: np.ndarray, k: int) -> list[int]:
    """Brute force: compare with everything. Always right, O(n) per query."""
    return np.argsort(distances(query, data))[:k].tolist()


def recall(found: list[int], truth: list[int]) -> float:
    """Fraction of the true nearest neighbours that the index returned."""
    return len(set(found) & set(truth)) / len(truth)


def _nearest_of(data: np.ndarray, query: np.ndarray, candidates: list[int], k: int) -> list[int]:
    """Exact ranking, but only among the candidates."""
    if not candidates:
        return []
    ids = np.array(candidates)
    return ids[np.argsort(distances(query, data[ids]))[:k]].tolist()


class LSHIndex:
    """Locality-sensitive hashing with random hyperplanes.

    Each hyperplane splits space in two; which side a vector falls on is one
    bit. n_bits hyperplanes give a bucket key. Vectors pointing in similar
    directions tend to get the same key. Several independent tables give a
    near neighbour several chances to share a bucket with the query.
    """

    def __init__(self, data: np.ndarray, n_tables: int = 8, n_bits: int = 10, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.data = data
        self._planes = rng.normal(size=(n_tables, n_bits, data.shape[1]))
        self._weights = 1 << np.arange(n_bits)  # turns a row of bits into one integer
        self._tables: list[defaultdict[int, list[int]]] = []
        for planes in self._planes:
            keys = ((data @ planes.T) > 0) @ self._weights
            table: defaultdict[int, list[int]] = defaultdict(list)
            for doc_id, key in enumerate(keys.tolist()):
                table[key].append(doc_id)
            self._tables.append(table)
        self.scanned = 0  # candidates examined by the last query

    def query(self, query: np.ndarray, k: int) -> list[int]:
        candidates: set[int] = set()
        for planes, table in zip(self._planes, self._tables):
            key = int(((planes @ query) > 0) @ self._weights)
            candidates.update(table.get(key, ()))
        self.scanned = len(candidates)
        return _nearest_of(self.data, query, sorted(candidates), k)


class IVFIndex:
    """Inverted file index: cluster the vectors, then search only the clusters
    whose centres are nearest the query.

    n_lists clusters are found with k-means. A query compares against the
    n_lists centres, then scans the members of the closest `nprobe` clusters.
    """

    def __init__(self, data: np.ndarray, n_lists: int = 32, iterations: int = 10, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.data = data
        self.centroids = data[rng.choice(len(data), size=n_lists, replace=False)].copy()
        for _ in range(iterations):  # k-means: assign to nearest centre, move centres
            assignment = self._assign(data)
            for c in range(n_lists):
                members = data[assignment == c]
                if len(members):
                    self.centroids[c] = members.mean(axis=0)
        assignment = self._assign(data)
        self.lists = [np.flatnonzero(assignment == c).tolist() for c in range(n_lists)]
        self.scanned = 0

    def _assign(self, vectors: np.ndarray) -> np.ndarray:
        # |v - c|^2 = |v|^2 + |c|^2 - 2 v.c ; |v|^2 does not affect which c is nearest.
        scores = (self.centroids ** 2).sum(axis=1) - 2 * vectors @ self.centroids.T
        return scores.argmin(axis=1)

    def query(self, query: np.ndarray, k: int, nprobe: int = 4) -> list[int]:
        nearest_lists = np.argsort(distances(query, self.centroids))[:nprobe]
        candidates = [doc_id for c in nearest_lists for doc_id in self.lists[c]]
        self.scanned = len(candidates)
        return _nearest_of(self.data, query, candidates, k)


class NSWIndex:
    """A navigable small-world graph: the bottom layer of HNSW.

    Every vector is a node linked to some of its nearest neighbours. A search
    starts at an entry node and repeatedly moves to neighbours that are closer
    to the query, keeping the best `ef` nodes found so far.
    """

    def __init__(self, data: np.ndarray, m: int = 8, ef_construction: int = 32) -> None:
        self.data = data
        self.m = m
        self.graph: dict[int, list[int]] = {0: []}
        self.scanned = 0
        for node in range(1, len(data)):
            found = self._search(data[node], ef_construction)
            neighbours = self._select(found, m)
            self.graph[node] = neighbours
            for other in neighbours:  # links go both ways
                links = self.graph[other]
                links.append(node)
                if len(links) > 2 * m:  # too many: choose again among them
                    ranked = sorted(zip(distances(data[other], data[links]).tolist(), links))
                    self.graph[other] = self._select(ranked, 2 * m)

    def _select(self, candidates: list[tuple[float, int]], limit: int) -> list[int]:
        """Choose up to `limit` neighbours from candidates sorted nearest first.

        Taking simply the nearest ones fails on clustered data: every link
        stays inside the cluster and the graph falls apart into islands. HNSW's
        rule keeps a candidate only if it is closer to the new node than to
        any neighbour already chosen, which spreads links in different
        directions. Skipped candidates fill any remaining slots.
        """
        chosen: list[int] = []
        skipped: list[int] = []
        for d, candidate in candidates:
            if len(chosen) == limit:
                break
            if not chosen or distances(self.data[candidate], self.data[chosen]).min() > d:
                chosen.append(candidate)
            else:
                skipped.append(candidate)
        return chosen + skipped[:limit - len(chosen)]

    def _search(self, query: np.ndarray, ef: int) -> list[tuple[float, int]]:
        """Best-first search. Returns up to ef (distance, node) pairs, nearest first."""
        entry = 0
        d = float(distances(query, self.data[[entry]])[0])
        visited = {entry}
        to_visit = [(d, entry)]    # min-heap: closest unexplored node first
        best = [(-d, entry)]       # max-heap of the ef best found; root is the worst of them
        self.scanned = 1
        while to_visit:
            d, node = heapq.heappop(to_visit)
            if len(best) >= ef and d > -best[0][0]:
                break  # the closest unexplored node is worse than everything we hold
            fresh = [n for n in self.graph[node] if n not in visited]
            if not fresh:
                continue
            visited.update(fresh)
            self.scanned += len(fresh)
            for dn, n in zip(distances(query, self.data[fresh]).tolist(), fresh):
                if len(best) < ef or dn < -best[0][0]:
                    heapq.heappush(to_visit, (dn, n))
                    heapq.heappush(best, (-dn, n))
                    if len(best) > ef:
                        heapq.heappop(best)
        return sorted((-negative, n) for negative, n in best)

    def query(self, query: np.ndarray, k: int, ef: int = 32) -> list[int]:
        return [node for _, node in self._search(query, max(ef, k))[:k]]


def evaluate(index, data: np.ndarray, queries: np.ndarray, k: int = 10, **params) -> tuple[float, float]:
    """(mean recall, mean fraction of the data examined) over the queries."""
    recalls, scanned = [], []
    for q in queries:
        recalls.append(recall(index.query(q, k, **params), exact_knn(data, q, k)))
        scanned.append(index.scanned / len(data))
    return float(np.mean(recalls)), float(np.mean(scanned))


def main() -> None:
    # Queries must come from the same distribution as the data, so generate
    # them together and hold the last 100 out.
    points = make_clustered_data(5_100, 32, clusters=40)
    data, queries = points[:5_000], points[5_000:]
    print(f"{len(data):,} vectors, {len(queries)} queries, top 10\n")
    print(f"{'index':28} {'recall':>7} {'scanned':>8}")
    print(f"{'exact (brute force)':28} {1.0:7.2f} {1.0:8.1%}")
    rows = [
        ("LSH, 8 tables x 10 bits", LSHIndex(data), {}),
        ("IVF, 64 lists, nprobe=1", ivf := IVFIndex(data, n_lists=64), {"nprobe": 1}),
        ("IVF, 64 lists, nprobe=4", ivf, {"nprobe": 4}),
        ("IVF, 64 lists, nprobe=16", ivf, {"nprobe": 16}),
        ("NSW, m=8, ef=10", nsw := NSWIndex(data), {"ef": 10}),
        ("NSW, m=8, ef=50", nsw, {"ef": 50}),
    ]
    for name, index, params in rows:
        r, s = evaluate(index, data, queries, **params)
        print(f"{name:28} {r:7.2f} {s:8.1%}")


if __name__ == "__main__":
    main()
