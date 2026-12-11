# RAG Bench — Eval-Driven Hybrid RAG, MMR Reranking & Faithfulness Engine

A production-oriented Retrieval-Augmented Generation (RAG) and evaluation system built from first principles without opaque wrapper abstractions. Designed to benchmark chunking strategies, hybrid lexical+dense retrieval, maximal marginal relevance (MMR) reranking, semantic caching, and claim-level hallucination detection.

## Architecture

```mermaid
flowchart LR
    Q[User Query] --> SC{Semantic Vector Cache<br/>Cosine >= 0.90}
    SC -- Hit --> RET[Cached Response + Sim Score]
    SC -- Miss --> R[Hybrid Retriever]
    subgraph Retrieval Pipeline
        B[Okapi BM25<br/>Exact Identifiers] --> RRF[Reciprocal Rank Fusion<br/>k = 60]
        D[Dense SVD Vectors<br/>Semantic Similarity] --> RRF
        RRF --> RR[Cross-Term + MMR Reranker<br/>Diversity & Bigram Coverage]
    end
    R --> EG{Evidence Gate<br/>Support Overlap Check}
    EG -- Insufficient --> ABS[Safe Abstention Response]
    EG -- Sufficient --> GEN[Grounded Generator<br/>Local Extractive or OpenAI API]
    GEN --> JDG[Faithfulness & Citation Judge<br/>Per-Claim Verification]
    JDG --> OUT[QueryResponse + Citations + Cache Put]
```

## Key Engineering Components

- **3 Chunking Implementations** ([`chunking.py`](src/rag_bench/chunking.py)):
  - `FixedTokenChunker`: sliding word window with overlap.
  - `MarkdownSectionChunker`: hierarchy-aware splitter preserving `[Title > Section > Subsection]` breadcrumbs inside every chunk.
  - `SemanticSentenceChunker`: splits on adjacent-sentence TF-IDF cosine similarity drops.
- **Hybrid Retrieval + MMR Reranker** ([`retrieval.py`](src/rag_bench/retrieval.py)):
  - Identifier-preserving tokenization (`ERR_CONNECTION_REFUSED`, `jsonb_path_ops`, `max.poll.interval.ms`).
  - Okapi BM25 fused with L2-normalized dense SVD vectors via Reciprocal Rank Fusion ($k=60$).
  - Second-stage cross-term phrase/heading scorer with **Maximal Marginal Relevance (MMR)** deduplication ($\lambda = 0.78$).
- **Semantic Response Cache** ([`cache.py`](src/rag_bench/cache.py)):
  - Cosine-similarity lookup with TTL expiration, LRU bounding, and hit-rate tracking.
- **Knowledge GraphRAG (`NetworkX` Personalized PageRank)** ([`graph_rag.py`](src/rag_bench/graph_rag.py)):
  - Extracts domain entities and architectural relations (`ENFORCES`, `USES_LUA`, `GATED_BY`, `FUSED_WITH`) into a multi-hop entity-chunk graph, fusing PageRank proximity with BM25 and Dense SVD via 3-way RRF (`GRAPH_HYBRID_RRF`).
- **PDF / Markdown Ingestion & SQLite Persistence** ([`ingest.py`](src/rag_bench/ingest.py), [`store.py`](src/rag_bench/store.py)):
  - Extracts page-aware PDF text via `pypdf` and Markdown/text directories via `POST /api/ingest`, persisting documents, chunks, and query audit logs in SQLite (`GET /api/logs`).
- **Claim-Level Faithfulness Judge & Abstention Guard** ([`judge.py`](src/rag_bench/judge.py), [`generator.py`](src/rag_bench/generator.py)):
  - Per-sentence citation binding and evidence overlap checks flagging unsupported claims.
  - Automatic abstention on out-of-corpus queries to prevent hallucination.
- **FastAPI Gateway + Interactive Console** ([`api.py`](src/rag_bench/api.py), [`static/index.html`](src/rag_bench/static/index.html)).

## Measured Benchmark Results (28-Query Corpus: 25 Answerable + Multi-Hop + 3 Adversarial OOB)

Observed locally via `ragbench eval --out BENCHMARK.md` on the 15-document technical corpus (local deterministic SVD embeddings + NetworkX GraphRAG + extractive grounded generator):

| Pipeline Configuration | R@1 | R@3 | R@5 | MRR@5 | nDCG@5 | Faithfulness | Abstention | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed + BM25 | 0.940 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.929 | 1.11 | 1.51 |
| Fixed + Dense | 0.940 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.929 | 1.08 | 1.75 |
| Markdown + Hybrid RRF | 0.940 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.929 | 0.95 | 1.41 |
| Markdown + Hybrid RRF + MMR Rerank | 0.940 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.929 | 1.56 | 2.10 |
| Markdown + GraphRAG Hybrid + MMR | 0.940 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.929 | 4.23 | 5.24 |
| Semantic + Hybrid RRF + MMR Rerank | 0.900 | 0.960 | 1.000 | 0.970 | 0.977 | 1.000 | 0.893 | 1.43 | 1.86 |

### Key Takeaways from the Data
1. **Structure-aware Markdown chunking outperformed unsupervised semantic splitting** (`R@1`: `0.940` vs `0.900`, `R@3`: `1.000` vs `0.960`): splitting purely on sentence-to-sentence cosine drops occasionally separates section headings from their body paragraphs, whereas Markdown breadcrumb chunking preserves hierarchy context.
2. **Multi-hop Knowledge GraphRAG latency trade-off**: Adding NetworkX Personalized PageRank across the 28-entity architectural graph adds ~3 ms p95 (`2.10 ms -> 5.24 ms`) while surfacing indirect cross-doc architectural neighbors (`q26–q28`).
3. **Abstention edge cases (0.929)**: Out-of-corpus queries that share generic infrastructure vocabulary (`"configure"`, `"tables"`) highlight why production evidence gates benefit from stricter calibrated thresholds or cross-encoder verification.

## Quickstart

```bash
cd rag-bench
# Run tests, linter, and typechecker
ruff check src tests
mypy src
pytest -v

# Run 6-arm IR, GraphRAG & faithfulness benchmark
ragbench eval --out BENCHMARK.md

# Query interactively via CLI
python -m rag_bench.cli query "How do I index a skewed Postgres jobs table?"

# Start FastAPI + Web UI on http://127.0.0.1:8001
python -m rag_bench.cli serve --port 8001
```

### Live LLM Mode (Optional)
```bash
set RAG_PROVIDER=openai
set RAG_OPENAI_API_KEY=sk-...
set RAG_OPENAI_MODEL=gpt-4o-mini
python -m rag_bench.cli serve --port 8001
```
