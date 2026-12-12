# Projects

24 projects: 21 track projects and 3 capstones. Each project gets a folder under `projects/` with a brief, starter code, a reference solution and a grading rubric as it is built. Projects with a link are built; the rest are planned.

"Done when" is the minimum bar. Every project also needs tests and a README that explains the design.

## Track projects

| ID | Project | Track | What you build | Done when |
|---|---|---|---|---|
| P01 | [Streaming CLI chat client](projects/P01-cli-chat/README.md) | 0 | A terminal chat app with streaming, conversation history, failure handling and an offline mock mode | It holds a multi-turn conversation and its tests pass without an API key |
| P02 | [Async data pipeline](projects/P02-async-data-pipeline/README.md) | 1 | A typed, tested pipeline that concurrently fetches, validates, cleans and stores 1,200 reviews from an unreliable API | It processes every record with rate limiting and retries, and over 90% test coverage |
| P03 | [Autocomplete and inverted-index engine](projects/P03-search-engine/README.md) | 2 | Prefix autocomplete with a trie and top-k ranking with a heap, over an inverted index | Search answers in under 10 ms at the 95th percentile on a 100k-document corpus |
| P04 | [PCA and gradient-descent visualizer](projects/P04-pca-and-optimizer-visualizer/README.md) | 3 | PCA via SVD and three optimizers from scratch, with plots of what they do | Your PCA matches scikit-learn's to numerical tolerance |
| P05 | [Autograd engine and MLP](projects/P05-autograd-engine-and-mlp/README.md) | 4 | A reverse-mode tensor autograd engine on NumPy and a multilayer perceptron trained with it | Gradients match PyTorch's and the MLP reaches 95% on handwritten digits |
| P06 | [PyTorch image classifier](projects/P06-pytorch-image-classifier/README.md) | 4 | A CNN with a full training loop, augmentation, checkpointing and an error analysis | It beats a stated baseline on CIFAR-10 and you can explain its worst mistakes |
| P07 | [Tokenizer and GPT from scratch](projects/P07-tokenizer-and-gpt-from-scratch/README.md) | 5 | A BPE tokenizer and a decoder-only transformer trained on a small corpus | The model generates coherent text and validation loss matches a reference range |
| P08 | [LoRA fine-tuned small model](projects/P08-lora-fine-tuned-small-model/README.md) | 5 | An instruction dataset, a LoRA fine-tune of a small open model, and a DPO preference-tuning pass | The tuned model beats the base model on your held-out eval |
| P09 | [Prompt evaluation suite](projects/P09-prompt-evaluation-suite/README.md) | 6 | A structured-extraction prompt with a golden set, an LLM judge and a regression test | A prompt change that lowers quality fails CI |
| P10 | [BM25 search engine](projects/P10-bm25-search-engine/README.md) | 7 | A keyword search engine with a positional index, BM25 ranking, phrase queries, persistence and an HTTP API | nDCG@10 is within 2 points of a reference BM25 (a public benchmark as a stretch goal) |
| P11 | [Hybrid search with reranking](projects/P11-hybrid-search-with-reranking/README.md) | 7 | BM25 plus vector search, fused with RRF and with weighted score fusion tuned on development data, then a learned reranker | You show, with numbers, that hybrid plus reranking beats either retriever alone |
| P12 | [Documentation Q&A with RAG](projects/P12-documentation-qa/README.md) | 8 | Ingestion of three formats, chunking, hybrid retrieval and grounded answers with verified citations over a documentation set (a real one as a stretch goal) | It scores above set thresholds for retrieval recall, faithfulness, citation validity and correctness on held-out questions |
| P13 | [Agentic RAG](projects/P13-agentic-rag/README.md) | 8 | A retriever exposed as a tool, with query routing, iterative retrieval and self-correction | It beats P12 on multi-hop questions in the same eval, with a significance test and call counts |
| P14 | ReAct agent from scratch | 9 | An agent loop in plain Python with tools, memory and a step budget | It solves a multi-step task suite with a recorded trajectory for each run |
| P15 | MCP server and client | 9 | An MCP server exposing tools and resources for a real data source, and a client that uses it | A standard MCP host can connect to it and call every tool |
| P16 | Coding-agent harness | 10 | A harness with file and shell tools, permission prompts, context compaction and subagents | It fixes a set of seeded bugs in a sample repo inside a sandbox |
| P17 | LangGraph multi-agent system with Langfuse | 11 | A supervisor and worker agents with checkpointing and human approval, traced end to end | Every run is visible in Langfuse with cost, latency and eval scores |
| P18 | Self-hosted inference service | 12 | A quantized open model served with llama.cpp and vLLM behind an OpenAI-compatible API | A load-test report gives time to first token, throughput and cost per million tokens |
| P19 | LLM gateway | 13 | A service with model routing, fallback, rate limiting, semantic caching and usage accounting | It survives a provider outage in a load test without failed requests |
| P20 | Train-evaluate-register-deploy pipeline | 14 | An automated pipeline with experiment tracking, a model registry and an eval gate | A worse model is blocked from promotion automatically |
| P21 | Harden and red-team an AI app | 15 | A secured CI/CD pipeline plus guardrails for an earlier project, and an automated attack suite | Scans pass, and the injection suite's success rate drops below a stated target |

## Capstones

Each capstone must pass the MLOps and security gates: evals in CI, dependency and image scanning, and guardrails.

| ID | Capstone | Uses tracks | What you build |
|---|---|---|---|
| P22 | Production RAG platform on AWS | 7, 8, 11, 13-16 | A multi-tenant RAG service with hybrid search, evals and Langfuse tracing, deployed on AWS with Terraform |
| P23 | Autonomous research agent | 9-11, 13, 15 | An agent with its own harness, MCP tools and memory that researches a question and writes a cited report |
| P24 | End-to-end LLM product | 5, 12, 14-16 | A fine-tuned small model served behind an API, with CI/CD, monitoring and a cost report |
