# 1.6 Packaging and environments

**Time:** about 2 hours. **Prerequisites:** 0.2, 1.1.

**After this lesson you can:**

- Read and write a `pyproject.toml`
- Explain version constraints, lock files and why both exist
- Lay out a project so its code is importable and installable
- Add optional dependency groups and a command-line entry point

## Why it matters

"It works on my machine" is a packaging failure. AI projects make it worse than usual: the libraries are large, move fast, and break compatibility often, and a model server built against one version of a GPU library will not start against another. A project that anyone, including a CI machine and a container build, can install with one command and get identical versions is the base everything in Tracks 14-16 stands on.

## Concept

### Imports, modules and packages

A **module** is a `.py` file. A **package** is a folder of modules, usually with an `__init__.py`. `import aicourse.llm` works only if Python can find a folder named `aicourse` in one of the places listed in `sys.path`: the script's own folder, the environment's `site-packages`, and a few others.

That is the whole mystery of `ModuleNotFoundError`: the thing you are importing is not on `sys.path`. The reliable fix is to **install your own project** into the environment, rather than depending on which folder you ran from.

### Project layout

```
my-project/
  pyproject.toml
  uv.lock
  src/
    my_project/
      __init__.py
      cli.py
  tests/
    test_cli.py
```

The `src/` layout forces tests to run against the installed package, not against whatever is in the current folder, which catches packaging mistakes early. This repository uses it for `src/aicourse`.

### pyproject.toml

One file declares everything about the project:

```toml
[project]
name = "my-project"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = ["pydantic>=2,<3"]

[project.optional-dependencies]
claude = ["anthropic>=2"]          # installed only on request

[project.scripts]
my-tool = "my_project.cli:main"    # creates a `my-tool` command

[dependency-groups]
dev = ["pytest>=8"]                # for developers, not for users of the package

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

- `dependencies` are what the package needs to run.
- `optional-dependencies` ("extras") are opt-in features: `uv sync --extra claude`. This course uses one so the base install does not pull in a model SDK.
- `dependency-groups` are for development: test runners, type checkers.
- `project.scripts` maps a command name to a function.

### Version constraints

Most packages use semantic versioning, `MAJOR.MINOR.PATCH`: a major bump may break your code, a minor bump adds features, a patch bump fixes bugs. That is a convention, not a guarantee.

| Constraint | Meaning |
|---|---|
| `>=2,<3` | Any 2.x. The usual choice for a library |
| `~=2.4` | Compatible release: `>=2.4,<3` |
| `~=2.4.1` | `>=2.4.1,<2.5` |
| `==2.4.1` | Exactly this version |
| none | Anything, including a future breaking release |

Versions are compared numerically, part by part: `2.10.0` is newer than `2.9.0`, although as text it sorts lower.

### Constraints versus lock files

Constraints say what is *acceptable*. A lock file records what was *chosen*: the exact version of every package, including dependencies of dependencies, with hashes.

| | `pyproject.toml` | `uv.lock` |
|---|---|---|
| Contains | Ranges for direct dependencies | Exact versions of everything |
| Written by | You | The tool |
| Purpose | Flexibility | Reproducibility |
| Commit it? | Yes | Yes, for applications |

Without a lock file, two installs a week apart can get different versions, and one of them breaks. With one, `uv sync` produces the same environment everywhere. Updating is a deliberate act: `uv lock --upgrade`, run the tests, commit.

### The commands

| Task | Command |
|---|---|
| Create a project | `uv init` |
| Add a dependency | `uv add pydantic` |
| Add a dev dependency | `uv add --dev pytest` |
| Install exactly what the lock says | `uv sync` |
| Run inside the environment | `uv run pytest` |
| Upgrade within constraints | `uv lock --upgrade` |

## Build it from scratch

To make constraints concrete, [version_spec.py](version_spec.py) implements them: about 70 lines that parse versions, evaluate specifiers and pick a version.

Parsing turns a version into a tuple of integers, because tuples compare element by element, exactly as versions should:

```python
parse_version("2.10.0") > parse_version("2.9.0")   # True:  (2, 10, 0) > (2, 9, 0)
"2.10.0" > "2.9.0"                                 # False: text comparison
```

`satisfies` checks every comma-separated clause, and `resolve` does what an installer does for a single package: filter the available versions by the constraint and take the newest.

```python
resolve("pkg>=2,<3", ["1.9.0", "2.0.0", "2.9.0", "2.10.0", "3.0.0"])   # "2.10.0"
```

A real resolver has a much harder job: it must find one version of *every* package that satisfies *all* constraints at once, including those that dependencies place on each other. When no such set exists, you get a dependency conflict (exercise 3).

## In production

- The `packaging` library is the real implementation of version parsing and specifiers; never ship your own.
- Applications pin with a lock file. Libraries published for others declare ranges and do not force exact versions on their users.
- Container images (lesson 15.1) install from the lock file, so the image is reproducible.
- GPU libraries are the hard case: PyTorch builds are tied to specific CUDA versions. Track 4 covers installing them.
- `pip` with `requirements.txt` and `venv` is the older workflow you will still meet; Poetry and PDM are alternatives to uv with the same ideas.

## Pitfalls

- **No lock file, or a lock file not committed.** Symptom: CI fails on code that passes locally, with no code change.
- **Unbounded constraints** such as bare `numpy`. A new major release breaks you on the next fresh install.
- **Over-pinning in a library.** `==` pins in a library make it impossible to install alongside anything else.
- **Naming a module after a library.** A local `openai.py`, `random.py` or `test.py` shadows the real one, and imports fail in confusing ways. This course keeps module names unique for the same reason.
- **Installing with `pip` into a uv-managed environment.** The lock file no longer describes what is installed. Use `uv add`.
- **Putting secrets or large data files in the package.** They ship to everyone who installs it.

## Exercises

See [exercises.md](exercises.md). Solutions: [version_spec_solutions.py](version_spec_solutions.py).

## Quiz

1. What causes `ModuleNotFoundError` for your own code, and what is the robust fix?
2. What is the difference between `dependencies`, an extra, and a dependency group?
3. Which is newer, `2.10.0` or `2.9.0`, and why does comparing them as strings fail?
4. What does `~=2.4.1` allow?
5. What does a lock file add over version constraints?

<details>
<summary>Answers</summary>

1. The package is not on `sys.path`. Install the project into the environment (which `uv sync` does) instead of relying on the working directory.
2. Always installed with the package; installed only when a user asks for that feature; installed only for development.
3. `2.10.0`. As strings, `"1"` sorts before `"9"`, so the comparison stops at the wrong answer.
4. Versions from 2.4.1 up to but not including 2.5.
5. The exact versions of all direct and indirect dependencies, so every install is identical.

</details>

## Interview questions

1. **How do you make a Python service reproducible across laptops, CI and production?** Declared constraints, a committed lock file, a pinned Python version, installs from the lock in CI and in the container image, and deliberate upgrades through tests.
2. **Application versus library: how do their dependency declarations differ?** Applications lock exact versions; libraries declare the widest ranges they support so they can coexist with other packages.
3. **Two of your dependencies require incompatible versions of a third. What do you do?** Read the resolver's explanation, check whether newer releases of either relax the constraint, upgrade or replace one, and as a last resort isolate one behind a service boundary.
4. **Why the `src/` layout?** Tests import the installed package rather than the working directory, so missing files and bad packaging configuration are caught before release.
