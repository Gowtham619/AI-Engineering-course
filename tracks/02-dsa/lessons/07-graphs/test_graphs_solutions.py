from graphs import Graph
from graphs_solutions import cheapest_path, count_islands, has_cycle, is_bipartite


def test_count_islands():
    grid = ["11000",
            "11000",
            "00100",
            "00011"]
    assert count_islands(grid) == 3
    assert count_islands([]) == 0 and count_islands(["000"]) == 0


def test_has_cycle():
    acyclic = Graph.from_edges([("a", "b"), ("b", "c"), ("a", "c")], directed=True)
    assert not has_cycle(acyclic)   # two routes to c is not a cycle
    cyclic = Graph.from_edges([("a", "b"), ("b", "c"), ("c", "a")], directed=True)
    assert has_cycle(cyclic)
    assert has_cycle(Graph.from_edges([("a", "a")], directed=True))


def test_cheapest_path():
    roads = Graph.from_edges([("A", "B", 1), ("B", "C", 2), ("A", "C", 10), ("C", "D", 1),
                              ("E", "F", 1)])
    assert cheapest_path(roads, "A", "D") == (4, ["A", "B", "C", "D"])
    assert cheapest_path(roads, "A", "A") == (0, ["A"])
    assert cheapest_path(roads, "A", "F") is None


def test_is_bipartite():
    square = Graph.from_edges([(1, 2), (2, 3), (3, 4), (4, 1)])
    triangle = Graph.from_edges([(1, 2), (2, 3), (3, 1)])
    assert is_bipartite(square) and not is_bipartite(triangle)
