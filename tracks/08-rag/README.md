# Track 8: Retrieval-Augmented Generation

**Outcome:** You can build a RAG system, prove with evals that it works, and extend it into agentic RAG.

**Prerequisites:** Tracks 6 and 7.

**Data:** a generated documentation set (`aicourse.docset`: 30 product guides in Markdown, HTML and PDF-extracted text, 142 questions of four kinds). Answers come from a simulated reader (`aicourse.reader`) whose rules copy reported model behaviour; retrieval, parsing, chunking and every check are real measurements. Each lesson says which numbers are which.

## Lessons

| # | Lesson | What you learn | Status |
|---|---|---|---|
| 8.1 | [RAG architecture](lessons/01-rag-architecture/README.md) | Ingest, retrieve, augment, generate; when RAG beats fine-tuning. | Written |
| 8.2 | [Document ingestion](lessons/02-document-ingestion/README.md) | Parsing PDFs, HTML and tables; metadata extraction. | Written |
| 8.3 | [Chunking strategies](lessons/03-chunking-strategies/README.md) | Fixed, recursive, semantic and structure-aware chunking; contextual retrieval. | Written |
| 8.4 | [Query transformation](lessons/04-query-transformation/README.md) | Rewriting follow-ups, HyDE, decomposition, iterative multi-hop retrieval, routing. | Written |
| 8.5 | [Generation and citations](lessons/05-generation-and-citations/README.md) | Grounded answers, source attribution, refusing when context is missing. | Written |
| 8.6 | [RAG evaluation](lessons/06-rag-evaluation/README.md) | Retrieval and answer metrics, test sets (real and synthetic), uncertainty, regression gates; Ragas-style metrics from scratch. | Written |
| 8.7 | [Advanced RAG](lessons/07-advanced-rag/README.md) | Parent-child retrieval, knowledge graphs and GraphRAG, structured extraction for aggregate questions, multimodal options. | Written |
| 8.8 | [Agentic RAG](lessons/08-agentic-rag/README.md) | Routing, iterative retrieval, self-correction, retrieval as a tool. | Written |
| 8.9 | [RAG in production](lessons/09-rag-in-production/README.md) | Freshness, access control, caching, cost and latency budgets. | Written |

## Projects

- **P12** [Documentation Q&A with RAG](../../projects/P12-documentation-qa/README.md)
- **P13** [Agentic RAG](../../projects/P13-agentic-rag/README.md)
