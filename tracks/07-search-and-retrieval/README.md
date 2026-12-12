# Track 7: Search and Retrieval

**Outcome:** You can build keyword, semantic and hybrid search and measure which one is better.

**Prerequisites:** Tracks 2 and 3.

## Lessons

| # | Lesson | What you learn | Status |
|---|---|---|---|
| 7.1 | [Information retrieval basics](lessons/01-information-retrieval-basics/README.md) | Documents, queries, relevance, precision, recall, MRR, nDCG. | Written |
| 7.2 | [BM25 from scratch](lessons/02-bm25-from-scratch/README.md) | Inverted indexes, TF-IDF, and the BM25 ranking function. | Written |
| 7.3 | [Keyword search in production](lessons/03-keyword-search-in-production/README.md) | Analyzers, stemming, Elasticsearch/OpenSearch, Postgres full-text. | Written |
| 7.4 | [Embedding models](lessons/04-embedding-models/README.md) | Bi-encoders, contrastive training, choosing and benchmarking a model. | Written |
| 7.5 | [Vector search](lessons/05-vector-search/README.md) | Exact vs approximate search, HNSW and IVF parameters, recall vs latency. | Written |
| 7.6 | [Vector databases](lessons/06-vector-databases/README.md) | pgvector, Qdrant, OpenSearch; filtering, metadata, scaling. | Written |
| 7.7 | [Hybrid search](lessons/07-hybrid-search/README.md) | Combining BM25 and vectors with reciprocal rank fusion. | Written |
| 7.8 | [Reranking](lessons/08-reranking/README.md) | Cross-encoders, late interaction (ColBERT), LLM rerankers. | Written |

## Projects

- **P10** [BM25 search engine](../../projects/P10-bm25-search-engine/README.md)
- **P11** [Hybrid search with reranking](../../projects/P11-hybrid-search-with-reranking/README.md)
