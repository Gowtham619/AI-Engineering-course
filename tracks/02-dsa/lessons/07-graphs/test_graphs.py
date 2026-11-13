import pytest

from graphs import (Graph, bfs_order, connected_components, dfs_order, dijkstra, shortest_path,
                    topological_levels, topological_order)


@pytest.fixture
def graph():
    #   A - B - D
    #   |   |   |
    #   C - E   F       G - H   (a separate component)
    return Graph.from_edges([("A", "B"), ("A", "C"), ("B", "D"), ("B", "E"), ("C", "E"),
                             ("D", "F"), ("G", "H")])


def test_adjacency_list(graph):
    assert graph.neighbours("B") == ["A", "D", "E"]
    assert set(graph.nodes) == set("ABCDEFGH")
    directed = Graph.from_edges([("x", "y")], directed=True)
    assert directed.neighbours("x") == ["y"] and directed.neighbours("y") == []


def test_bfs_visits_by_distance(graph):
    assert bfs_order(graph, "A") == ["A", "B", "C", "D", "E", "F"]


def test_dfs_goes_deep_first(graph):
    assert dfs_order(graph, "A") == ["A", "B", "D", "F", "E", "C"]


def test_shortest_path(graph):
    assert shortest_path(graph, "A", "F") == ["A", "B", "D", "F"]
    assert shortest_path(graph, "C", "D") in (["C", "A", "B", "D"], ["C", "E", "B", "D"])
    assert shortest_path(graph, "A", "A") == ["A"]
    assert shortest_path(graph, "A", "H") is None


def test_connected_components(graph):
    components = connected_components(graph)
    assert [sorted(c) for c in components] == [list("ABCDEF"), ["G", "H"]]


@pytest.fixture
def workflow():
    # An agent workflow: an edge means "must finish before".
    return Graph.from_edges([
        ("parse question", "search web"), ("parse question", "search docs"),
        ("search web", "rank results"), ("search docs", "rank results"),
        ("rank results", "write answer"), ("write answer", "check citations"),
    ], directed=True)


def test_topological_levels_show_what_can_run_in_parallel(workflow):
    assert topological_levels(workflow) == [
        ["parse question"], ["search web", "search docs"], ["rank results"],
        ["write answer"], ["check citations"]]


def test_topological_order_respects_every_edge(workflow):
    order = topological_order(workflow)
    position = {node: i for i, node in enumerate(order)}
    for node in workflow.nodes:
        for neighbour in workflow.neighbours(node):
            assert position[node] < position[neighbour]


def test_cycle_is_detected(workflow):
    workflow.add_edge("check citations", "search web")  # a loop back
    with pytest.raises(ValueError, match="cycle"):
        topological_levels(workflow)


def test_dijkstra_prefers_cheap_routes_over_short_ones():
    roads = Graph.from_edges([("A", "B", 1), ("B", "C", 2), ("A", "C", 10), ("C", "D", 1),
                              ("E", "F", 1)])
    distances = dijkstra(roads, "A")
    assert distances == {"A": 0, "B": 1, "C": 3, "D": 4}   # A-C direct costs 10; via B costs 3
    assert "E" not in distances                            # unreachable
