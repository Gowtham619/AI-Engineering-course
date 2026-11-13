# Exercises: 1.6 Packaging and environments

Coding solutions are in [version_spec_solutions.py](version_spec_solutions.py).

## 1. Bump a version

Write `bump(version, part)` where `part` is `"major"`, `"minor"` or `"patch"`: `bump("1.4.2", "minor")` returns `"1.5.0"`. Lower parts reset to zero.

## 2. Check a lock against requirements

Write `check_lock(requirements, locked)` where `requirements` is a list such as `["anthropic>=2,<3", "numpy>=2"]` and `locked` maps package names to exact versions. Return a list of problems: a requirement the locked version does not satisfy, or a package missing from the lock. This is the check `uv sync --locked` performs.

## 3. Detect a conflict

Write `conflict(spec_a, spec_b, available)` that returns `True` when no available version satisfies both constraints. Two packages that each depend on a third with constraints like these cannot be installed together.

## 4. Build and install a real package

No solution file; the test is that the last command works.

1. In a new folder, run `uv init --package wordcount`.
2. In `src/wordcount/`, write a function that counts words in a file and a `main()` that reads a path from `sys.argv` and prints the count.
3. Register it under `[project.scripts]` as `wordcount = "wordcount:main"`.
4. Run `uv sync`, then `uv run wordcount README.md`.
5. Add `pytest` as a dev dependency, write one test, and run it.
6. Look at `uv.lock`. Which packages are in it that you never asked for, and why?

## 5. Read this repository's configuration

Open this repository's `pyproject.toml` and answer:

1. What does `uv sync --extra claude` install that `uv sync` does not?
2. Why are `numpy` and `pytest` under `[dependency-groups]` and not `dependencies`?
3. What does `[tool.hatch.build.targets.wheel] packages = ["src/aicourse"]` do?

<details>
<summary>Answers</summary>

1. The `anthropic` SDK and its dependencies.
2. They are needed to run the lessons and tests, not by the `aicourse` package itself, which has no runtime dependencies.
3. It tells the build backend which folder is the package, so `aicourse` is installed into the environment and importable from anywhere.

</details>
