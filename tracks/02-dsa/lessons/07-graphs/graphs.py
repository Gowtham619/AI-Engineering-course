"""Lesson 2.7: graphs, traversal, ordering and shortest paths."""
from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Hashable, Iterable

Node = Hashable


class Graph:
    """A graph as an adjacency list: each node maps to its neighbours and edge weights."""

    def __init__(self, directed: bool = False) -> None:
        self.directed = directed
        self._edges: dict[Node, dict[Node, float]] = {}

    def add_node(self, node: Node) -> None:
        self._edges.setdefault(node, {})

    def add_edge(self, a: Node, b: Node, weight: float = 1.0) -> None:
        self.add_node(a)
        self.add_node(b)
        self._edges[a][b] = weight
        if not self.directed:
            self._edges[b][a] = weight

    def neighbours(self, node: Node) -> list[Node]:
        return list(self._edges[node])

    def weight(self, a: Node, b: Node) -> float:
        return self._edges[a][b]

    @property
    def nodes(self) -> list[Node]:
        return list(self._edges)

    @classmethod
    def from_edges(cls, edges: Iterable[tuple], directed: bool = False) -> Graph:
        graph = cls(directed)
        for edge in edges:
            graph.add_edge(*edge)
        return graph


def bfs_order(graph: Graph, start: Node) -> list[Node]:
    """Breadth-first: visit everything one step away, then two steps, and so on."""
    seen = {start}
    queue = deque([start])
    order = []
    while queue:
        node = queue.popleft()
        order.append(node)
        for neighbour in graph.neighbours(node):
            if neighbour not in seen:
                seen.add(neighbour)  # mark when queued, not when visited, to avoid duplicates
                queue.append(neighbour)
    return order


def dfs_order(graph: Graph, start: Node) -> list[Node]:
    """Depth-first: follow one path as far as it goes, then back up. Uses a stack."""
    seen: set[Node] = set()
    stack = [start]
    order = []
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        order.append(node)
        # Reversed so neighbours are visited in the order they were added.
        stack.extend(n for n in reversed(graph.neighbours(node)) if n not in seen)
    return order


def shortest_path(graph: Graph, start: Node, goal: Node) -> list[Node] | None:
    """Fewest edges from start to goal, ignoring weights, or None if unreachable.

    BFS reaches nodes in order of distance, so the first time it reaches the
    goal is by a shortest route. `parent` records how each node was reached.
    """
    parent: dict[Node, Node | None] = {start: None}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if node == goal:
            path = []
            while node is not None:
                path.append(node)
                node = parent[node]
            return path[::-1]
        for neighbour in graph.neighbours(node):
            if neighbour not in parent:
                parent[neighbour] = node
                queue.append(neighbour)
    return None


def connected_components(graph: Graph) -> list[list[Node]]:
    """Groups of nodes that can reach each other (undirected graphs)."""
    seen: set[Node] = set()
    components = []
    for node in graph.nodes:
        if node not in seen:
            component = bfs_order(graph, node)
            seen.update(component)
            components.append(component)
    return components


def topological_levels(graph: Graph) -> list[list[Node]]:
    """Group the nodes of a directed acyclic graph into levels.

    An edge a -> b means "a must finish before b". Every node in a level
    depends only on earlier levels, so a whole level can run in parallel.
    Raises ValueError if there is a cycle. (Kahn's algorithm.)
    """
    blockers = {node: 0 for node in graph.nodes}  # unfinished prerequisites per node
    for node in graph.nodes:
        for neighbour in graph.neighbours(node):
            blockers[neighbour] += 1

    level = [node for node in graph.nodes if blockers[node] == 0]
    levels = []
    done = 0
    while level:
        levels.append(level)
        done += len(level)
        ready = []
        for node in level:
            for neighbour in graph.neighbours(node):
                blockers[neighbour] -= 1
                if blockers[neighbour] == 0:
                    ready.append(neighbour)
        level = ready
    if done != len(graph.nodes):
        raise ValueError("graph has a cycle: no valid order exists")
    return levels


def topological_order(graph: Graph) -> list[Node]:
    return [node for level in topological_levels(graph) for node in level]


def dijkstra(graph: Graph, start: Node) -> dict[Node, float]:
    """Cheapest total weight from start to every reachable node.

    Always expand the closest node not yet finished, taken from a heap.
    Requires weights that are not negative.
    """
    distance: dict[Node, float] = {start: 0.0}
    heap: list[tuple[float, int, Node]] = [(0.0, 0, start)]
    counter = 1  # tie-breaker, so nodes themselves are never compared
    while heap:
        d, _, node = heapq.heappop(heap)
        if d > distance[node]:
            continue  # a stale entry: a cheaper route was found after this was pushed
        for neighbour in graph.neighbours(node):
            candidate = d + graph.weight(node, neighbour)
            if candidate < distance.get(neighbour, float("inf")):
                distance[neighbour] = candidate
                heapq.heappush(heap, (candidate, counter, neighbour))
                counter += 1
    return distance
