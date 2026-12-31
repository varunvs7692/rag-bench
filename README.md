# RAG Bench — Neural ColBERT, Contextual HyDE & Faithfulness Engine

[![CI](https://github.com/varunvs7692/rag-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/varunvs7692/rag-bench/actions/workflows/ci.yml)

![Live Contextual RAG SSE Stream, Faithfulness Meter & Citations](docs/console_rag.png)

A production-oriented Retrieval-Augmented Generation (RAG) and evaluation system built from first principles without opaque wrapper abstractions. Features **Token-Level Neural ColBERT `MaxSim`**, **Contextual Retrieval + Deterministic HyDE**, **Public `BeIR/scifact` Benchmarking**, **Local `SmolLM2-135M` + MS-MARCO CrossEncoder Groundedness Scorer**, **OpenCV Multimodal Upload**, **`pgvector` HNSW + `RedisSemanticCache`**, **Automatic PII Scrubbing + Bearer Auth + Rate Limiter + Prometheus `/metrics`** ([`security_metrics.py`](src/rag_bench/security_metrics.py)).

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
- **Anthropic-Style Contextual Retrieval & Deterministic HyDE Expansion** ([`contextual.py`](src/rag_bench/contextual.py)):
  - Prepends document title, hierarchical breadcrumbs, and abstract lead (`[Context | Title: ... | Section: ... | Summary: ...]`) prior to indexing.
  - Uses deterministic heuristic query-passage synthesis (`synthesize_hyde_passage`, zero API key) paired with `MS-MARCO CrossEncoder` (`RetrievalStrategy.CONTEXTUAL_HYDE_CROSSENCODER`).
- **Local Pretrained Neural Synthesis (`SmolLM2-135M`), CrossEncoder Relevance Groundedness Scorer & Streaming SSE** ([`local_llm.py`](src/rag_bench/local_llm.py), [`judge.py`](src/rag_bench/judge.py), [`api.py`](src/rag_bench/api.py)):
  - Zero-API-key grounded generation via cached `HuggingFaceTB/SmolLM2-135M-Instruct` (`use_local_llm=True`), fused claim verification via `cross-encoder/ms-marco-MiniLM-L-6-v2` (`verify_semantic_entailment` — relevance-based CrossEncoder heuristic fused with lexical overlap, not an MNLI classifier), and real-time `POST /api/query/stream` SSE pipeline telemetry.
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

Observed locally on the 15-document technical corpus (local deterministic SVD embeddings + NetworkX GraphRAG + extractive grounded generator). `ragbench eval --out BENCHMARK.md` evaluates the **7 local arms** (saved in [`BENCHMARK.md`](BENCHMARK.md)); the 8th CPU neural `MS-MARCO CrossEncoder` row below was measured separately (expect minor run-to-run latency variance between snapshots):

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

## Public Academic `BeIR/scifact` Evaluation (Full Corpus: 5,183 Abstracts × 300 Test Queries)

Measured via `python -m rag_bench.cli scifact --corpus-limit 0 --query-limit 0` against the complete public HuggingFace `mteb/scifact` test split (`5,183` documents, all `300` test queries, zero sampling bias):

| Strategy (Contextual Chunks) | Recall@1 | Recall@3 | Recall@10 | MRR@10 | nDCG@10 | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Neural ColBERT MaxSim (BGE Tokens)** | **0.5183** | **0.6838** | **0.8159** | **0.6384** | **0.6752** | 497.09 | 1371.18 |
| Contextual HyDE + MS-MARCO Fusion | 0.4967 | 0.6659 | 0.7881 | 0.6142 | 0.6523 | 1505.46 | 1896.92 |
| Contextual BGE + MS-MARCO Fusion | 0.4967 | 0.6659 | 0.7881 | 0.6141 | 0.6522 | 1517.91 | 1613.32 |
| Contextual BM25 | 0.4961 | 0.6458 | 0.7648 | 0.6015 | 0.6367 | **46.68** | **79.75** |
| Contextual Hybrid RRF (BM25 + 96-dim SVD) | 0.2422 | 0.4108 | 0.6130 | 0.3621 | 0.4184 | 71.49 | 166.38 |

### Honest Observations (Full Corpus vs Subset)
- **Full-corpus realism (`5,183` docs vs `350`-doc slice):** Scaling from `350` abstracts (`0.910 nDCG@10`) to all `5,183` abstracts drops `Neural ColBERT MaxSim` to **`0.6752` nDCG@10 (`0.8159` R@10)**, still beating `BM25` (`+0.0385` nDCG@10, `+5.11%` R@10) and `MS-MARCO CrossEncoder` (`+0.0230` nDCG@10) at lower latency (`497 ms` vs `1518 ms` p50).
- **Negative finding — Unweighted `BM25 + SVD RRF` (`0.4184` nDCG@10):** At 5K-abstract scale, generic 96-dim TF-IDF/SVD blurs domain vocabulary, so equal-weight RRF actually hurts BM25 (`0.6367 -> 0.4184`). Replacing SVD with BGE + token-level MaxSim or CrossEncoder fixes that degradation.
- **Deterministic HyDE ceiling:** Rule-based HyDE matches non-HyDE `BGE + MS-MARCO` (`0.6523` vs `0.6522` nDCG@10) without an external LLM expanding paraphrases cleanly.

## Contrastive BGE Fine-Tuning, Multi-BEIR (`NFCorpus`) & NLI Calibration

1. **BM25 Hard-Negative InfoNCE (`ragbench contrastive-train`)**: Mined `128` hardest lexical BM25 distractors strictly from `mteb/scifact` `qrels/train.tsv` (disjoint from `qrels/test.tsv`), tuning top transformer blocks (`3.70M / 33.36M = 11.08%` params, loss `1.457 -> 0.9898`, `165.45s` CPU). On **`80` held-out `test.tsv` queries × `1,000` docs**: `nDCG@10` rose **`0.7642 -> 0.7757` (`+0.0115`)**, `MRR@10` **`0.7375 -> 0.7537` (`+0.0162`)**, `Recall@1` **`0.6410 -> 0.6473`**.
2. **Cross-Domain OOD Transfer (`ragbench beir-multi`, `50` queries each)**: Evaluating both `SciFact` (`600` docs) and unseen medical `NFCorpus` (`1,047` docs):
   - **`scifact`**: Zero-Shot BGE `0.7878` &rarr; **Fine-Tuned BGE `0.8141` nDCG@10** (`33.85 ms` p50), BGE+MS-MARCO `0.8791` (`1635.2 ms`).
   - **`nfcorpus` (Zero-Shot OOD)**: Contextual BM25 `0.3789`, BGE Zero-Shot `0.4644`, BGE+MS-MARCO `0.4222` (`1681.5 ms`), **Fine-Tuned BGE `0.4755` (`+0.0111` at `32.48 ms` — `51.8×` faster & `+0.0533` above CrossEncoder fusion)**.
3. **Ground-Truth Judge Calibration (`ragbench judge-calibrate --nli`, 16 curated cases) & Threshold Sweep:**
   - `lexical`: `Acc=81.25%`, `F1=0.7692`, `kappa=0.625` | `msmarco`: `Acc=93.75%`, `F1=0.9412`, **`kappa=0.875`** | `nli_deberta` (`nli-deberta-v3-xsmall`): `Acc=75.0%`, **`Precision=100.0%`**, `Recall=50.0%`, `kappa=0.500` (invariant across thresholds `0.15..0.55` on stratified dev/held-out halves due to bimodal `neutral` OOD predictions, [`results/nli_sweep.json`](results/nli_sweep.json)).
4. **Full-Corpus Controlled Negative-Mining Ablation + Bootstrap Significance (`ragbench contrastive-ablation`):** Evaluated zero-shot vs matched `Random-Neg InfoNCE` vs `BM25 Hard-Neg InfoNCE` (`128` triples, `2` epochs) across **all `5,183` SciFact docs × `300` test queries** and **`3,633` NFCorpus docs × `100` queries**:
   - **SciFact (`5,183 × 300`):** `Zero-Shot BGE` `0.5849 nDCG@10` -> **`Random-Neg InfoNCE` `0.6179`** (`+0.0330`, `95% CI [+0.0180, +0.0483]`, **$p=0.001$**), **`BM25 Hard-Neg InfoNCE` `0.6121`** (`+0.0272`, `95% CI [+0.0136, +0.0414]`, **$p=0.001$**). Direct comparison `Hard-Neg vs Random-Neg` is non-significant (`-0.0058`, $p=0.1359$), showing un-denoised BM25 top negatives contain unannotated false negatives and domain adaptation drives the lift ([`results/contrastive_ablation.json`](results/contrastive_ablation.json)).
   - **Full-Corpus Fusion Sweep ([`results/fusion_study.md`](results/fusion_study.md), [`results/fusion_study.csv`](results/fusion_study.csv)):** On all `5,183 × 300` SciFact queries, `Hybrid RRF (BM25 + BGE Zero-Shot, k=20)` reaches **`0.6610 nDCG@10`**, beating `Hybrid RRF (BM25 + BGE-FT, k=60)` (`0.6596`), `Hybrid RRF (BM25 + BGE Zero-Shot, k=60)` (`0.6508`), weighted `MS-MARCO` fusions (`0.6478–0.6514`), and `MS-MARCO CrossEncoder Only` (`0.5579`).
   - **NFCorpus OOD (`3,633 × 100`):** Zero forgetting (`0.3681 -> 0.3764`, $p=0.0969$).
5. **Live `gemini-3.5-flash-lite` HyDE vs Template HyDE (`scripts/llm_hyde_study.py`, `5,183` docs × `50` queries):**
   - `BGE Dense` `0.6408`, `Template HyDE Dense` `0.6337`, **`Live Gemini HyDE Dense` `0.7138`** (**`+0.0730`** over BGE Dense, $p=0.010$; **`+0.0801`** over Template HyDE, $p=0.003$). Paired with `BM25+Dense RRF` + `MS-MARCO CrossEncoder`, marginal lift saturates (`0.7447 -> 0.7459`, $p=0.1219$, n.s.; [`results/llm_hyde_study.json`](results/llm_hyde_study.json), [`results/llm_hyde_study.md`](results/llm_hyde_study.md)).
6. **O(Δ) Incremental Indexing, Deterministic Query Router & CI Baseline Diff Gate** ([`router.py`](src/rag_bench/router.py), [`eval_diff.py`](src/rag_bench/eval_diff.py), [`SECURITY.md`](SECURITY.md)): Upserts BM25 statistics, Dense vectors, Knowledge Graph nodes, and ColBERT token matrices incrementally without rebuilding existing documents. Zero-network `route_query()` (`POST /api/route` and optional `auto_route=true` on `/api/query` and `/api/query/stream`) selects `BM25`/`HYBRID_RRF` for exact identifiers, `GRAPH_HYBRID_RRF`/CRAG for multi-clause queries, and `COLBERT_MAXSIM`/`HYBRID_RRF_RERANK` for conceptual queries. `ragbench eval-gate` accepts optional `--baseline`, `--max-drop`, and `--output` for per-arm regression diffing.

## Quickstart

```bash
cd rag-bench
# Run linter, strict typecheck (29 files), and pytest suite (fast CI: pytest -m "not slow")
ruff check src tests
mypy src
pytest -m "not slow" -v
pytest -v

# Run full BeIR/SciFact academic benchmark + 7-arm structural ablation
python -m rag_bench.cli scifact --corpus-limit 0 --query-limit 0
ragbench eval --out BENCHMARK.md

# Query interactively via CLI
python -m rag_bench.cli query "How do I index a skewed Postgres jobs table?"

# Start FastAPI + Web UI on http://127.0.0.1:8001
python -m rag_bench.cli serve --port 8001
```

### Reusable GitHub Action Eval Gate ([`action.yml`](action.yml))
Fail any PR if retrieval quality drops below your `nDCG@10` floor on BeIR datasets:

```yaml
jobs:
  rag-eval-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: varunvs7692/rag-bench@main
        with:
          min-ndcg: '0.50'
          corpus-limit: '400'
          query-limit: '25'
          # Optional baseline diffing:
          # baseline-path: 'results/beir_baseline.json'
          # max-drop: '0.015'
```

### Live LLM Mode (Optional)
```bash
set RAG_PROVIDER=openai
set RAG_OPENAI_API_KEY=sk-...
set RAG_OPENAI_MODEL=gpt-4o-mini
python -m rag_bench.cli serve --port 8001
```

## What This Proves / What This Does NOT Prove

| What Is Proven (Verified Locally) | What Is NOT Proven Here |
|---|---|
| Full public `BeIR/scifact` (`5,183` corpus docs × `300` test queries) evaluation in [`results/fusion_study.md`](results/fusion_study.md) (`Hybrid RRF BM25+BGE k=20` = `0.6610 nDCG@10` beats weighted `MS-MARCO` fusions `0.6478–0.6514` and `MS-MARCO Only` `0.5579`) and controlled contrastive ablation in [`results/contrastive_ablation.json`](results/contrastive_ablation.json) (`Random-Neg` `0.6179` vs `Hard-Neg` `0.6121`, `p=0.1359` n.s.; both beat zero-shot `0.5849` at `p=0.001`). | Internal 15-doc / 28-query corpus saturates at `1.000` (`R@3`, `R@5`, `MRR@5`, `nDCG@5`, `Faithfulness`) on 5 of 7 local arms (`BENCHMARK.md`), so it does **not** differentiate hybrid, rerank, GraphRAG, or CrossEncoder quality; smaller `350`–`1,000` doc SciFact slices also inflate scores versus full-corpus `5,183`-doc runs. |
| Working BGE + `MS-MARCO` CrossEncoder reranking, token-level ColBERT `MaxSim`, OpenCV diagram ingestion, SSE pipeline, PII redaction (incl. `/api/crag`), upload size/extension guards, symlink-confined `/api/ingest`, and Prometheus `/metrics`. | Heuristic `synthesize_hyde_passage` is a static template (`0.6337` vs `0.6408` BGE Dense); real LLM HyDE lift requires an external LLM ([`results/llm_hyde_study.md`](results/llm_hyde_study.md): `+0.0730` dense lift `p=0.010`, saturates to `+0.0012` `p=0.1219` after RRF+CrossEncoder). `build_contextual_chunks` uses deterministic title/section/160-char header enrichment, **not** Anthropic LLM-generated contextual summaries. |
| 3-judge Cohen's κ calibration on 16 curated cases (`lexical` `0.625`, `msmarco` `0.875`, `nli_deberta` `0.500` threshold-invariant across `0.15..0.55` in [`results/nli_sweep.json`](results/nli_sweep.json)) and fast CI verification (`ruff`, `mypy --strict`, `pytest -m "not slow"`). | Default `msmarco` semantic judge uses `cross-encoder/ms-marco-MiniLM-L-6-v2` **query-passage relevance** fused 50/50 with lexical overlap — **not** a calibrated 3-class MNLI entailment classifier. Also not proven: SPLADE, multi-node Qdrant/Milvus, live `pgvector`/`Redis` cluster latency, or multi-turn cloud LLM answer quality (`OPENAI_API_KEY` unset; local mode uses extractive + `SmolLM2-135M`). |

## Attribution, Citation & License

Built and maintained by **Varun Sahu** ([@varunvs7692](https://github.com/varunvs7692)). Licensed under the **[Apache License, Version 2.0](LICENSE)** (see [`NOTICE`](NOTICE) and [`CITATION.cff`](CITATION.cff); earlier releases `<= v0.2.0` were distributed under MIT, and `>= v0.2.1` are licensed under Apache-2.0).

If RAG Bench helps your retrieval pipeline or research, please keep attribution intact and feel free to embed this optional badge:

```markdown
[![Evaluated with RAG Bench](https://img.shields.io/badge/evaluated%20with-RAG%20Bench-10b981)](https://github.com/varunvs7692/rag-bench)
```

```bibtex
@software{sahu2026ragbench,
  author  = {Sahu, Varun},
  title   = {RAG Bench},
  year    = {2026--2027},
  version = {0.2.1},
  url     = {https://github.com/varunvs7692/rag-bench}
}
```

Contributions are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), and [`SECURITY.md`](SECURITY.md).
