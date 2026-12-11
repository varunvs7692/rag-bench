# RAG Retrieval & Groundedness Benchmark

| Pipeline Configuration | R@1 | R@3 | R@5 | MRR@5 | nDCG@5 | Faithfulness | Abstention | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed + BM25 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.920 | 2.19 | 2.69 |
| Fixed + Dense | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.920 | 2.32 | 2.69 |
| Markdown + Hybrid RRF | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.920 | 2.00 | 2.83 |
| Markdown + Hybrid RRF + MMR Rerank | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.920 | 3.66 | 4.90 |
| Semantic + Hybrid RRF + MMR Rerank | 0.955 | 0.955 | 1.000 | 0.966 | 0.974 | 1.000 | 0.880 | 3.29 | 4.02 |
