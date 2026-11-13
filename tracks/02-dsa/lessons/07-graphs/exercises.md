# Exercises: 2.7 Graphs

Solutions are in [graphs_solutions.py](graphs_solutions.py). Reuse the lesson's `Graph`.

## 1. Count islands

A grid of `"1"` (land) and `"0"` (water) is given as a list of strings. Write `count_islands(grid)` returning the number of groups of land cells connected up, down, left or right. You never build a `Graph`: a cell's neighbours are computed from its coordinates. This "implicit graph" is the usual form in interviews.

## 2. Detect a cycle in a directed graph

Write `has_cycle(graph)`. A plain visited set is not enough: reaching an already-visited node by a second route is not a cycle. Use depth-first search with three states per node: unvisited, on the current path, finished. A cycle exists exactly when you meet a node that is on the current path.

Check that `a → b`, `b → c`, `a → c` is reported as acyclic.

## 3. Cheapest path with its route

The lesson's `dijkstra` returns distances only. Write `cheapest_path(graph, start, goal)` returning `(total cost, [nodes on the route])`, or `None` if the goal is unreachable. Record each node's parent when you improve its distance, as `shortest_path` does.

## 4. Two-colouring

Write `is_bipartite(graph)`: can the nodes be coloured with two colours so that no edge joins two nodes of the same colour? Colour the start node, give each neighbour the other colour, and report failure if an edge ever joins equal colours. A square is bipartite; a triangle is not.

## 5. Run a workflow

Write `run_workflow(graph, tasks)` where `tasks` maps each node name to a zero-argument function. Execute the functions in an order that respects the edges, and return the names in the order they ran. Then write a second version that takes the levels from `topological_levels` and runs each level concurrently with `asyncio.gather` or a thread pool. What should happen to the dependents of a task that raises?

<details>
<summary>Answer</summary>

There is no single right answer, and choosing is the design work. The usual options are: fail the whole run; skip every task downstream of the failure while unrelated branches continue; or retry the task first. Whatever you choose, tasks that depend on a failed task must not run as if it had succeeded.

</details>

## 6. Stretch: a small knowledge graph

Build a directed graph of facts as `(subject, relation, object)` triples, such as `("Ada Lovelace", "wrote about", "Analytical Engine")`. Write a function that, given an entity, returns every fact within two hops. This neighbourhood lookup is the retrieval step of GraphRAG.
