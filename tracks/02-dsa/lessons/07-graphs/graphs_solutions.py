"""Solutions to the coding exercises for lesson 2.7."""
from __future__ import annotations

import heapq
from collections.abc import Sequence

from graphs import Graph, Node


def count_islands(grid: Sequence[str]) -> int:
    """Exercise 1: groups of '1' cells connected up, down, left or right.

    The grid is a graph that is never built: a cell's neighbours are computed
    from its coordinates.
    """
    rows, cols = len(grid), len(grid[0]) if grid else 0
    seen: set[tuple[int, int]] = set()
    islands = 0
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] != "1" or (r, c) in seen:
                continue
            islands += 1
            stack = [(r, c)]
            seen.add((r, c))
            while stack:
                row, col = stack.pop()
                for nr, nc in ((row + 1, col), (row - 1, col), (row, col + 1), (row, col - 1)):
                    if (0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == "1"
                            and (nr, nc) not in seen):
                        seen.add((nr, nc))
                        stack.append((nr, nc))
    return islands


def has_cycle(graph: Graph) -> bool:
    """Exercise 2: does a directed graph contain a cycle? Depth-first search
    with three states: unvisited, on the current path, finished."""
    ON_PATH, DONE = 1, 2
    state: dict[Node, int] = {}

    def visit(node: Node) -> bool:
        state[node] = ON_PATH
        for neighbour in graph.neighbours(node):
            if state.get(neighbour) == ON_PATH:
                return True  # an edge back to something we are still inside
            if neighbour not in state and visit(neighbour):
                return True
        state[node] = DONE
        return False

    return any(node not in state and visit(node) for node in graph.nodes)


def cheapest_path(graph: Graph, start: Node, goal: Node) -> tuple[float, list[Node]] | None:
    """Exercise 3: Dijkstra that also returns the route."""
    distance: dict[Node, float] = {start: 0.0}
    parent: dict[Node, Node | None] = {start: None}
    heap: list[tuple[float, int, Node]] = [(0.0, 0, start)]
    counter = 1
    while heap:
        d, _, node = heapq.heappop(heap)
        if node == goal:
            path: list[Node] = []
            step: Node | None = node
            while step is not None:
                path.append(step)
                step = parent[step]
            return d, path[::-1]
        if d > distance[node]:
            continue
        for neighbour in graph.neighbours(node):
            candidate = d + graph.weight(node, neighbour)
            if candidate < distance.get(neighbour, float("inf")):
                distance[neighbour] = candidate
                parent[neighbour] = node
                heapq.heappush(heap, (candidate, counter, neighbour))
                counter += 1
    return None


def is_bipartite(graph: Graph) -> bool:
    """Exercise 4: can the nodes be split into two groups with no edge inside a group?"""
    colour: dict[Node, int] = {}
    for start in graph.nodes:
        if start in colour:
            continue
        colour[start] = 0
        stack = [start]
        while stack:
            node = stack.pop()
            for neighbour in graph.neighbours(node):
                if neighbour not in colour:
                    colour[neighbour] = 1 - colour[node]
                    stack.append(neighbour)
                elif colour[neighbour] == colour[node]:
                    return False
    return True
