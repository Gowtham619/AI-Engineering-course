# AI Engineering Course — Design

Date: 2026-11-13. Status: approved.

## Goal

A self-study course that takes a programmer who is new to AI to job-ready AI engineer. "Job-ready" means the learner has built and shipped the systems that hiring tests: search, RAG, agents, harnesses, fine-tuned and self-hosted models, and deployed, monitored, secured applications.

## Audience

Knows basic programming in some language. Python, DSA and math are refresher tracks, not from-zero tracks.

## Form

A git repo of Markdown lessons with runnable Python code, exercises, and projects.

```
README.md            entry point
SYLLABUS.md          track overview
PROJECTS.md          catalog of all 24 projects
templates/           lesson template
src/aicourse/        shared code: provider-agnostic LLM client with an offline mock, fake data sources for projects
tests/               tests for src/aicourse
tracks/NN-slug/
  README.md          outcome, prerequisites, lesson list with status
  lessons/NN-slug/
    README.md        the lesson
    *.py             from-scratch implementation
    test_*.py        tests for it
    exercises.md     exercises
    *_solutions.py   exercise solutions, with their own test file
projects/PNN-slug/   brief, starter code, reference solution, rubric (added as built)
```

## Content

18 tracks (0-17), 156 lessons, 24 projects (21 track projects and 3 capstones). The track and lesson list lives in `SYLLABUS.md` and the track READMEs; the projects in `PROJECTS.md`. Those files are the source of truth, not this document.

## Lesson format

Every lesson has the same sections, in this order:

1. Why it matters
2. Concept
3. Build it from scratch
4. In production (the library or service people actually use)
5. Pitfalls
6. Exercises (in `exercises.md`, solutions in `<topic>_solutions.py`)
7. Quiz
8. Interview questions

Non-code lessons (career, parts of system design) drop sections 3 and 4.

## Code rules

- All lesson and project code runs under `pytest`; CI runs the whole suite.
- Module and test file names are unique across the repo (`bm25.py`, `test_bm25.py`, `bm25_solutions.py`), because pytest imports lesson folders by putting them on `sys.path`.
- From-scratch implementations use the standard library, NumPy or PyTorch only.
- Code that calls an LLM is provider-agnostic, defaults to Claude, and has an offline mock mode so tests pass without an API key. The shared client is built with lesson 0.4.
- NumPy, pandas, Pydantic, scikit-learn, matplotlib, mypy and pytest are in the default dev group. Heavy dependencies (PyTorch, vLLM, LangGraph) are optional dependency groups, so the base install stays small: `uv sync --group dl` adds PyTorch. Tests that need an optional dependency skip themselves when it is absent.

## Build order

1. Phase 1: repo scaffold, syllabus, project catalog, lesson template, one exemplar lesson (7.2 BM25 from scratch).
2. Later phases: tracks in number order, each track's lessons followed by its projects. Capstones last.

Each lesson's status is tracked in its track README (`Planned` or `Written`).

## Out of scope

No course website, video, or auto-grading service. No guarantee of employment; the course's claim is limited to what the learner builds.
