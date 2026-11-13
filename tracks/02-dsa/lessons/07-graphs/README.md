# 2.7 Graphs

**Time:** about 3.5 hours. **Prerequisites:** 2.4, 2.6.

**After this lesson you can:**

- Represent a graph as an adjacency list
- Traverse it breadth-first and depth-first, and say which to use when
- Order the steps of a workflow with a topological sort, and detect cycles
- Find shortest paths with BFS and with Dijkstra's algorithm

## Why it matters

Agent systems are graphs. LangGraph, which you will use in Track 11, makes that literal: nodes are steps, edges say what runs next. A workflow where "search" and "summarize" must both finish before "write" is a directed acyclic graph, and the order to run it in is a topological sort. Knowledge graphs, used by GraphRAG (lesson 8.7), store entities as nodes and relations as edges. The HNSW index inside most vector databases is a graph that you search by walking (lesson 2.10). And graph problems are a staple of interviews.

## Concept

### Vocabulary

A **graph** is a set of nodes and the edges between them.

- **Directed** edges go one way (a → b: "a must run before b"). **Undirected** edges go both ways (a road).
- **Weighted** edges carry a number: a cost, a distance, a latency.
- A **cycle** is a path that returns to where it started. A directed graph with no cycles is a **DAG**.
- A tree is a connected graph with no cycles.

### Representation

The adjacency list maps each node to its neighbours:

```python
{"A": ["B", "C"], "B": ["A", "D", "E"], "C": ["A", "E"], ...}
```

It uses memory proportional to nodes plus edges, and listing a node's neighbours is immediate. The alternative, an n × n matrix, makes "is there an edge?" O(1) but costs O(n²) memory, which is only reasonable for small or dense graphs.

### Two traversals

Both visit every node reachable from a start, and both must remember what they have seen, or a cycle makes them loop forever.

| | Breadth-first (BFS) | Depth-first (DFS) |
|---|---|---|
| Uses | A queue | A stack, or recursion |
| Order | Everything 1 step away, then 2 steps, ... | One path to its end, then back up |
| Finds | Shortest path by number of edges | A path, not necessarily the shortest |
| Good for | Fewest hops, level structure | Cycle detection, ordering, exploring all options |

For this graph, starting at A:

```
A - B - D
|   |   |
C - E   F
```

BFS visits `A, B, C, D, E, F`: A's neighbours first, then theirs. DFS visits `A, B, D, F, E, C`: it follows A → B → D → F to the end before backing up.

Both are O(nodes + edges).

### Shortest paths

- **Unweighted**: BFS. Because it reaches nodes in order of distance, the first time it reaches the goal is by a shortest route. Record each node's parent to rebuild the path.
- **Weighted, no negative weights**: Dijkstra's algorithm. Always expand the cheapest unfinished node, taken from a heap. It is BFS with a priority queue instead of a plain queue.

### Topological sort

Given a DAG where an edge a → b means "a before b", a topological order lists the nodes so every edge points forward. Kahn's algorithm:

1. Count each node's incoming edges: its unfinished prerequisites.
2. Every node with a count of zero is ready. Run them.
3. For each finished node, decrement the count of the nodes it points to. Any that reach zero become ready.
4. Repeat. If nodes remain that never became ready, there is a cycle and no valid order exists.

Worked example, a small research workflow:

```
parse question -> search web  -> rank results -> write answer -> check citations
               -> search docs ->
```

| Round | Ready (can run in parallel) |
|---|---|
| 1 | parse question |
| 2 | search web, search docs |
| 3 | rank results |
| 4 | write answer |
| 5 | check citations |

Grouping by round gives **levels**: everything in a level can run concurrently, which is how an orchestrator turns a dependency graph into parallel execution.

## Build it from scratch

[graphs.py](graphs.py), tested in [test_graphs.py](test_graphs.py).

BFS, where the only subtlety is marking a node as seen when it is queued, not when it is visited, so it cannot be queued twice:

```python
def bfs_order(graph, start):
    seen = {start}
    queue = deque([start])
    order = []
    while queue:
        node = queue.popleft()
        order.append(node)
        for neighbour in graph.neighbours(node):
            if neighbour not in seen:
                seen.add(neighbour)
                queue.append(neighbour)
    return order
```

Change `deque` and `popleft` to a list and `pop`, and you have DFS. That one-line difference, queue versus stack, is the whole distinction.

`topological_levels` implements the table above and raises `ValueError` on a cycle. The test adds an edge from "check citations" back to "search web" and asserts that it is rejected.

`dijkstra` uses a heap and lazy deletion: when a cheaper route to a node is found, a new entry is pushed and the stale one is skipped when it surfaces.

```python
d, _, node = heapq.heappop(heap)
if d > distance[node]:
    continue        # stale: a cheaper route was found after this was pushed
```

The test shows why weights matter: A to C directly costs 10, but A → B → C costs 3.

## In production

- **Agent frameworks.** LangGraph graphs may contain cycles on purpose: an agent loop is "call the model, run tools, repeat". A cycle needs a stop condition and a step limit, or it runs forever.
- **Workflow engines** such as Airflow and Prefect require DAGs and execute them level by level, as in this lesson.
- `networkx` is the standard Python graph library for analysis. For very large graphs, graph databases such as Neo4j.
- `graphlib.TopologicalSorter` in the standard library does topological sorting, including the "what is ready now" interface that parallel executors need.
- Build systems, package managers (lesson 1.6) and spreadsheet recalculation are all topological sorts.

## Pitfalls

- **No visited set.** On any graph with a cycle, the traversal never ends.
- **Marking nodes visited when dequeued** instead of when enqueued. The same node gets queued many times; on dense graphs this is a real slowdown.
- **DFS for shortest paths.** It finds a path, not the shortest.
- **BFS on a weighted graph.** It minimizes the number of edges, not the total weight.
- **Dijkstra with negative weights.** It gives wrong answers; use Bellman-Ford.
- **Recursive DFS on a deep graph.** Python's recursion limit; use an explicit stack.
- **Forgetting disconnected parts.** A single traversal reaches only one component. Loop over all nodes.

## Exercises

See [exercises.md](exercises.md). Solutions: [graphs_solutions.py](graphs_solutions.py).

## Quiz

1. What data structure does BFS use, and DFS?
2. Why does BFS find the shortest path in an unweighted graph?
3. What does a topological sort need to be true of the graph?
4. How does Kahn's algorithm detect a cycle?
5. When must you use Dijkstra instead of BFS?
6. What do topological levels tell an orchestrator?

<details>
<summary>Answers</summary>

1. A queue; a stack (or the call stack).
2. It visits nodes in order of their distance from the start, so the first arrival at a node is by a shortest route.
3. It must be directed and have no cycles.
4. Nodes on a cycle never reach zero remaining prerequisites, so fewer nodes are output than exist.
5. When edges have different non-negative weights.
6. Which steps have no dependency on each other and can run in parallel.

</details>

## Interview questions

1. **BFS or DFS: how do you choose?** BFS for fewest steps and level order; DFS for exhaustive exploration, cycle detection and topological ordering; note memory differences on wide versus deep graphs.
2. **Given tasks with prerequisites, can they all be completed, and in what order?** Topological sort; a cycle means no.
3. **Count connected groups in a grid.** Treat cells as nodes with up to four neighbours; flood fill with BFS or DFS; O(rows × columns).
4. **Explain Dijkstra's algorithm and its complexity.** A heap of tentative distances; O((nodes + edges) log nodes); fails with negative edges.
5. **How would you execute an agent workflow defined as a dependency graph?** Validate it is acyclic, compute levels, run each level concurrently with a limit, pass outputs along edges, and decide what one failure does to dependents.
6. **An agent graph has a loop. How do you keep it safe?** Explicit termination condition, a maximum step count, a budget for tokens and time, and detection of repeated states.
