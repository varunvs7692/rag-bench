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
- **PDF / Markdown Ingestion & SQLite Persistence** ([`ingest.py`](src/rag_bench/ingest.py), [`store.py`](src/rag_bench/store.py)):
  - Extracts page-aware PDF text via `pypdf` and Markdown/text directories via `POST /api/ingest`, persisting documents, chunks, and query audit logs in SQLite (`GET /api/logs`).
- **Claim-Level Faithfulness Judge & Abstention Guard** ([`judge.py`](src/rag_bench/judge.py), [`generator.py`](src/rag_bench/generator.py)):
  - Per-sentence citation binding and evidence overlap checks flagging unsupported claims.
  - Automatic abstention on out-of-corpus queries to prevent hallucination.
- **FastAPI Gateway + Interactive Console** ([`api.py`](src/rag_bench/api.py), [`static/index.html`](src/rag_bench/static/index.html)).

## Measured Benchmark Results (25-Query Corpus: 22 Answerable + 3 Adversarial OOB)

Observed locally via `ragbench eval --out BENCHMARK.md` on the 15-document technical corpus (local deterministic SVD embeddings + extractive grounded generator):

| Pipeline Configuration | R@1 | R@3 | R@5 | MRR@5 | nDCG@5 | Faithfulness | Abstention | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed + BM25 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.920 | 2.19 | 2.69 |
| Fixed + Dense | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.920 | 2.32 | 2.69 |
| Markdown + Hybrid RRF | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.920 | 2.00 | 2.83 |
| Markdown + Hybrid RRF + MMR Rerank | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.920 | 3.66 | 4.90 |
| Semantic + Hybrid RRF + MMR Rerank | 0.955 | 0.955 | 1.000 | 0.966 | 0.974 | 1.000 | 0.880 | 3.29 | 4.02 |

### Key Takeaways from the Data
1. **Structure-aware Markdown chunking outperformed unsupervised semantic splitting** (`R@1`: `1.000` vs `0.955`): splitting purely on sentence-to-sentence cosine drops occasionally separates section headings from their body paragraphs, whereas Markdown breadcrumb chunking preserves hierarchy context.
2. **Reranking latency vs accuracy trade-off**: Adding the Cross-Term + MMR reranker adds ~1.6–2.0 ms p95 latency (`2.83 ms -> 4.90 ms`), which is negligible on 15 documents and critical on larger noisy corpora where diverse multi-chunk evidence matters.
3. **Abstention edge cases (0.920)**: Out-of-corpus queries that share generic infrastructure vocabulary (`"configure"`, `"tables"`) highlight why production evidence gates benefit from stricter calibrated thresholds or cross-encoder verification.

## Quickstart

```bash
cd rag-bench
# Run tests, linter, and typechecker
ruff check src tests
mypy src
pytest -v

# Run 5-arm IR & faithfulness benchmark
python -m rag_bench.cli eval --out BENCHMARK.md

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
