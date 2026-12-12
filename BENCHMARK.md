# RAG Retrieval & Groundedness Benchmark

| Pipeline Configuration | R@1 | R@3 | R@5 | MRR@5 | nDCG@5 | Faithfulness | Abstention | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed + BM25 | 0.940 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.929 | 1.08 | 1.30 |
| Fixed + Dense | 0.940 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.929 | 0.93 | 1.05 |
| Markdown + Hybrid RRF | 0.940 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.929 | 0.95 | 1.30 |
| Markdown + Hybrid RRF + MMR Rerank | 0.940 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.929 | 1.40 | 1.74 |
| Markdown + GraphRAG Hybrid + MMR | 0.940 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.929 | 3.47 | 3.74 |
| Markdown + ColBERT MaxSim | 0.840 | 0.980 | 0.980 | 0.927 | 0.938 | 1.000 | 0.857 | 1.51 | 1.89 |
| Semantic + Hybrid RRF + MMR Rerank | 0.900 | 0.960 | 1.000 | 0.970 | 0.977 | 1.000 | 0.893 | 1.31 | 2.06 |
