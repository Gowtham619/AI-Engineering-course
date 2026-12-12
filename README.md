# AI Engineering Course

A hands-on course that takes a programmer who is new to AI to job-ready AI engineer. You learn each idea by building it from scratch, then by using the production tool, then by shipping a project.

**New content will be added every Friday. Have suggestions? Feel free to drop me a note at [mailto:gowtham619@gmail.com](mailto:gowtham619@gmail.com).**

**Status:** in progress. The full syllabus and project catalog are written. Tracks [0](tracks/00-orientation/README.md), [1](tracks/01-python/README.md), [2](tracks/02-dsa/README.md), [3](tracks/03-math/README.md), [4](tracks/04-ml-and-deep-learning/README.md), [5](tracks/05-transformers-and-llms/README.md), [6](tracks/06-prompt-and-context-engineering/README.md), [7](tracks/07-search-and-retrieval/README.md) and [8](tracks/08-rag/README.md) are complete with their projects. Each track README shows which lessons are written.

## What it covers

18 tracks, 156 lessons, 24 projects. See [SYLLABUS.md](SYLLABUS.md) and [PROJECTS.md](PROJECTS.md).

- **Foundations:** Python, data structures and algorithms, math
- **Models:** machine learning, deep learning, transformers, foundation models, small language models, fine-tuning, RLHF
- **Applications:** prompt and context engineering, keyword search and BM25, embeddings, RAG, agentic RAG, agents, MCP, harness engineering
- **Tools:** LangChain, LangGraph, LlamaIndex, CrewAI, vendor agent SDKs, Langfuse
- **Production:** inference engineering, system design, MLOps, DevSecOps and AI security, AWS deployment
- **Career:** portfolio, resume, interviews

## Who it is for

You can already program in some language. You do not need prior ML, and you do not need a GPU for most of the course.

## How a lesson works

Every lesson follows the same structure ([template](templates/LESSON_TEMPLATE.md)): why it matters, the concept, a from-scratch implementation, the production version, pitfalls, exercises with solutions, a quiz, and interview questions.

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

```bash
uv run pytest
```

Track 4 onward uses PyTorch, which is a large optional install. Tests that need it are skipped until you add it:

```bash
uv sync --group dl
```

## Repo layout

```
src/aicourse/   shared code: LLM client with an offline mock, fake review API, synthetic corpus
SYLLABUS.md     track overview
PROJECTS.md     all 24 projects
tracks/         one folder per track: README plus lessons/
projects/       project briefs, starter code and solutions (added as built)
templates/      lesson template
docs/specs/     course design
```
