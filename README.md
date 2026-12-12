# RAG Bench — Neural ColBERT, Contextual HyDE & Faithfulness Engine

![Live Contextual RAG SSE Stream, Faithfulness Meter & Citations](docs/console_rag.png)

A production-oriented Retrieval-Augmented Generation (RAG) and evaluation system built from first principles without opaque wrapper abstractions. Features **Token-Level Neural ColBERT `MaxSim`**, **Anthropic-style Contextual Retrieval + HyDE**, **Public `BeIR/scifact` Benchmarking**, **Local `SmolLM2-135M` + CrossEncoder NLI Claim Judge**, **OpenCV Multimodal Upload**, **`pgvector` HNSW + `RedisSemanticCache`**, **Automatic PII Scrubbing + Bearer Auth + Rate Limiter + Prometheus `/metrics`** ([`security_metrics.py`](src/rag_bench/security_metrics.py)).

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
- **ColBERT Late-Interaction `MaxSim` & Corrective RAG (CRAG)** ([`colbert.py`](src/rag_bench/colbert.py), [`crag.py`](src/rag_bench/crag.py)):
  - Token-level multi-vector `MaxSim(Q, D)` scorer (`COLBERT_MAXSIM`), plus `CorrectiveRagAgent` (`POST /api/crag`) decomposing multi-hop queries, grading chunks (`CORRECT`/`AMBIGUOUS`/`INCORRECT`), rewriting ambiguous hops, and triggering fallback flags.
- **Anthropic-Style Contextual Retrieval & HyDE Expansion** ([`contextual.py`](src/rag_bench/contextual.py)):
  - Prepends document title, hierarchical breadcrumbs, and abstract lead (`[Context | Title: ... | Section: ... | Summary: ...]`) prior to indexing.
  - Supports **Hypothetical Document Embeddings (`HyDE`)** query blending paired with `MS-MARCO CrossEncoder` (`RetrievalStrategy.CONTEXTUAL_HYDE_CROSSENCODER`).
- **Local Pretrained Neural Synthesis (`SmolLM2-135M`), Semantic NLI Judge & Streaming SSE** ([`local_llm.py`](src/rag_bench/local_llm.py), [`judge.py`](src/rag_bench/judge.py), [`api.py`](src/rag_bench/api.py)):
  - Zero-API-key grounded generation via cached `HuggingFaceTB/SmolLM2-135M-Instruct` (`use_local_llm=True`), fused claim verification via `MS-MARCO CrossEncoder` (`verify_semantic_entailment`), and real-time `POST /api/query/stream` SSE pipeline telemetry.
- **Public Academic `BeIR/scifact` Benchmark** ([`beir_scifact.py`](src/rag_bench/beir_scifact.py)):
  - Fetches & evaluates real `mteb/scifact` (`corpus.jsonl`, `queries.jsonl`, `qrels/test.tsv`) directly from HuggingFace (`Recall@1`, `Recall@10`, `MRR@10`, `nDCG@10`).
- **Real Pretrained HuggingFace Bi-Encoder & Cross-Encoder** ([`neural_models.py`](src/rag_bench/neural_models.py)):
  - Supports `BAAI/bge-small-en-v1.5` (`HuggingFaceBiEncoder`) and `cross-encoder/ms-marco-MiniLM-L-6-v2` (`HuggingFaceCrossEncoder`) as drop-in neural retrieval and reranking stages (`NEURAL_BGE_CROSSENCODER`).
- **Multimodal Visual Layout & VLM OCR Ingestion** ([`multimodal.py`](src/rag_bench/multimodal.py)):
  - OpenCV (`cv2`) adaptive grid/table/diagram region detector + `POST /api/ingest/upload` supporting `.pdf`, `.md`, `.png`, `.jpg` with optional OpenAI-compatible Vision OCR.
- **PostgreSQL `pgvector` HNSW & Distributed Redis Cache** ([`pgvector_store.py`](src/rag_bench/pgvector_store.py), [`redis_cache.py`](src/rag_bench/redis_cache.py)):
  - Production `pgvector` HNSW cosine distance store (`<=>`) and Redis TTL semantic cache with automatic local SQLite/in-memory fallback.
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
| Fixed + BM25 | 0.940 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.929 | 1.60 | 2.56 |
| Fixed + Dense | 0.940 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.929 | 1.52 | 2.09 |
| Markdown + Hybrid RRF | 0.940 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.929 | 1.02 | 1.77 |
| Markdown + Hybrid RRF + MMR Rerank | 0.940 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.929 | 1.80 | 3.04 |
| Markdown + GraphRAG Hybrid + MMR | 0.940 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.929 | 5.11 | 7.21 |
| Markdown + ColBERT MaxSim | 0.840 | 0.980 | 0.980 | 0.927 | 0.938 | 1.000 | 0.857 | 2.21 | 3.47 |
| Semantic + Hybrid RRF + MMR Rerank | 0.900 | 0.960 | 1.000 | 0.970 | 0.977 | 1.000 | 0.893 | 1.98 | 3.03 |
| **Markdown + Hybrid RRF + MS-MARCO CrossEncoder (CPU Neural)** | **0.940** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **0.929** | **431.34** | **614.42** |

### Key Takeaways from the Data
1. **Structure-aware Markdown chunking outperformed unsupervised semantic splitting** (`R@1`: `0.940` vs `0.900`, `R@3`: `1.000` vs `0.960`): splitting purely on sentence-to-sentence cosine drops occasionally separates section headings from their body paragraphs, whereas Markdown breadcrumb chunking preserves hierarchy context.
2. **ColBERT MaxSim vs Exact IDF Weighting**: Subword char-ngram late-interaction `MaxSim` reaches `0.980 R@3` (`3.47 ms p95`) without BM25 IDF weights, demonstrating why production ColBERT pipelines either combine lexical IDF or use contextual transformer token embeddings for Rank-1 precision.
3. **Multi-hop Knowledge GraphRAG & CRAG**: Adding NetworkX Personalized PageRank adds ~4 ms p95 (`3.04 ms -> 7.21 ms`) while surfacing indirect cross-doc architectural neighbors (`q26–q28`), and `CorrectiveRagAgent` isolates multi-hop sub-queries and filters noisy chunks before generation.
4. **Abstention edge cases (0.929)**: Out-of-corpus queries that share generic infrastructure vocabulary (`"configure"`, `"tables"`) highlight why production evidence gates benefit from stricter calibrated thresholds or cross-encoder verification.

## Public Academic `BeIR/scifact` Evaluation (350 Scientific Abstracts, 25 Test Queries)

Measured via `python run.py scifact --corpus-limit 350 --query-limit 25` against real public ground-truth `qrels/test.tsv` from HuggingFace `mteb/scifact`:

| Strategy (Contextual Chunks) | Recall@1 | Recall@10 | MRR@10 | nDCG@10 | p95 Latency (ms) |
|---|---:|---:|---:|---:|---:|
| **Neural ColBERT MaxSim (BGE Tokens)** | **0.800** | **0.960** | **0.893** | **0.910** | 53.43 |
| Contextual BGE + MS-MARCO Fusion | 0.760 | **0.960** | 0.868 | 0.886 | 2220.63 |
| Contextual HyDE + MS-MARCO Fusion | 0.760 | **0.960** | 0.868 | 0.886 | 1409.89 |
| Contextual BM25 | 0.700 | **0.960** | 0.828 | 0.863 | **6.36** |
| Contextual Hybrid RRF (BM25 + SVD) | 0.600 | 0.920 | 0.751 | 0.790 | 6.75 |

## Quickstart

```bash
cd rag-bench
# Run linter, strict typecheck (24 files), and full test suite (15 tests)
ruff check src tests
mypy src
pytest -v

# Run public BeIR/SciFact academic benchmark + 7-arm structural ablation
python run.py scifact --corpus-limit 350 --query-limit 25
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
