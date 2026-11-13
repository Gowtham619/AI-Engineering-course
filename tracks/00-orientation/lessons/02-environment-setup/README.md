# 0.2 Environment setup

**Time:** about 1 hour. **Prerequisites:** none.

**After this lesson you can:**

- Run the course's code and tests on your machine
- Manage Python versions and dependencies with `uv`
- Store an API key without leaking it
- Decide where to run code that needs a GPU

## Why it matters

Most beginners lose their first week to a broken environment: the wrong Python, packages installed globally, a key pasted into a file and pushed to GitHub. A reproducible setup is also the first thing a team expects of you.

## Concept

### What you need

| Tool | Why | Check |
|---|---|---|
| A terminal | Everything in this course runs from it | |
| Git | Version control for your work | `git --version` |
| uv | Installs Python and manages dependencies | `uv --version` |
| Python 3.11+ | The course language; `uv` can install it | `uv run python --version` |
| An editor | VS Code, PyCharm, or anything with Python support | |

Install `uv` from its [official instructions](https://docs.astral.sh/uv/getting-started/installation/). If you do not have a recent Python:

```bash
uv python install 3.12
```

On Windows, use WSL2 (Ubuntu). Much of the tooling in the later tracks assumes Linux or macOS.

### Virtual environments, and why uv

A Python project's dependencies must be isolated from every other project's, or they will conflict. A virtual environment is a per-project folder (`.venv`) holding that project's packages. `uv` creates and manages it for you from two files:

- `pyproject.toml` declares what the project needs.
- `uv.lock` records the exact versions that were installed, so everyone gets the same ones.

You never activate anything by hand. `uv sync` makes the environment match the lock file, and `uv run <command>` runs a command inside it.

### Set up the course

Fork or clone the repository, then from its root:

```bash
uv sync
```

```bash
uv run pytest
```

Every test should pass. Then run the checker from this lesson:

```bash
uv run python tracks/00-orientation/lessons/02-environment-setup/check_env.py
```

It reports your Python version, whether `git` and `uv` are found, and whether a model API key is set. A missing key is fine for now.

### API keys

You can do the whole course's tests without a key, because the shared client has an offline mock (lesson 0.4). To talk to a real model you need a key from a provider. The course defaults to Claude; create a key in the [Claude Console](https://platform.claude.com/), then install the SDK:

```bash
uv sync --extra claude
```

Put the key in an environment variable named `ANTHROPIC_API_KEY`. For this course, add the export line to your shell profile (`~/.zshrc` or `~/.bashrc`) and open a new terminal.

Three rules for secrets:

1. Never write a key into code or a notebook.
2. Never commit one. This repo's `.gitignore` already excludes `.env`.
3. If a key leaks, revoke it in the provider's console immediately. Deleting the commit is not enough; assume it was copied.

Set a monthly spend limit in the provider's console before you start. The course's exercises cost a few dollars in total if you use small prompts, but a loop with a bug can spend much more.

### Where to run GPU code

You need no GPU until Track 4, and most of the course runs on a laptop CPU.

| Option | Good for | Limits |
|---|---|---|
| Your laptop (CPU) | Tracks 0-3, 6-11, small models | Slow for training |
| Apple Silicon (MPS) | Small training runs, local inference | Some libraries lack support |
| Google Colab or Kaggle free tier | Tracks 4-5 training exercises | Session time limits |
| Rented cloud GPU by the hour | Fine-tuning and serving (Tracks 5, 12) | Costs money; remember to shut it down |

Each lesson that needs a GPU says so at the top and gives a CPU-sized variant.

## Build it from scratch

[check_env.py](check_env.py) is a short script that checks the items in the table above. Read it: it uses only the standard library (`sys`, `shutil`, `os`) and is your first example of the course's code style, with small pure functions that are easy to test in [test_check_env.py](test_check_env.py).

## Pitfalls

- **Using `pip install` globally.** Symptom: it works in one project and breaks another. Always go through `uv`.
- **Running `python` instead of `uv run python`.** You get the system Python without the project's packages, and an `ImportError`.
- **Committing `.env` or a notebook with a key in its output.** Check `git status` and `git diff --staged` before every commit.
- **Leaving a cloud GPU running.** Set a calendar reminder or an auto-shutdown when you start one.

## Exercises

1. Run the three commands above and get a clean result from each.
2. Create a throwaway project with `uv init`, add a dependency with `uv add requests`, and look at what changed in `pyproject.toml` and `uv.lock`.
3. Make a private GitHub repository for your course work and push your fork to it. You will add every project to it.
4. Set a spend limit in your provider's console.

## Quiz

1. What problem does a virtual environment solve?
2. What is the difference between `pyproject.toml` and `uv.lock`?
3. You pushed a commit containing an API key. What do you do first?
4. Why prefer `uv run pytest` over `pytest`?

<details>
<summary>Answers</summary>

1. It isolates one project's dependencies from every other project's.
2. `pyproject.toml` states what the project needs; `uv.lock` pins the exact versions installed.
3. Revoke the key. Then remove it from the code and history.
4. It guarantees the command runs inside the project's environment with the locked dependencies.

</details>

## Interview questions

1. **How do you make a Python project reproducible for a teammate?** Declared dependencies, a lock file, a pinned Python version, one documented command to set up and one to test, CI running the same commands.
2. **How do you handle secrets in development and in production?** Environment variables locally, never in the repo; a secrets manager and short-lived credentials in production; rotation and least privilege. Track 15 covers this in depth.
