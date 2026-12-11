# RAG Retrieval & Groundedness Benchmark

| Pipeline Configuration | R@1 | R@3 | R@5 | MRR@5 | nDCG@5 | Faithfulness | Abstention | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed + BM25 | 0.940 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.929 | 1.11 | 1.51 |
| Fixed + Dense | 0.940 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.929 | 1.08 | 1.75 |
| Markdown + Hybrid RRF | 0.940 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.929 | 0.95 | 1.41 |
| Markdown + Hybrid RRF + MMR Rerank | 0.940 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.929 | 1.56 | 2.10 |
| Markdown + GraphRAG Hybrid + MMR | 0.940 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.929 | 4.23 | 5.24 |
| Semantic + Hybrid RRF + MMR Rerank | 0.900 | 0.960 | 1.000 | 0.970 | 0.977 | 1.000 | 0.893 | 1.43 | 1.86 |
