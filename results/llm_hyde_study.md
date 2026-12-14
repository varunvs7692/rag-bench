# Live LLM HyDE Study (`scifact/test`, 5183 Docs x 50 Queries)

- **Hypothetical Doc Generator:** `gemini-3.5-flash-lite` via `https://generativelanguage.googleapis.com/v1beta/openai/`

| Retrieval Arm | Recall@1 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| Contextual BM25 | 0.6400 | 0.8990 | 0.7435 | 0.7742 |
| BGE Zero-Shot Dense | 0.4790 | 0.7560 | 0.6129 | 0.6408 |
| Template HyDE Dense | 0.4790 | 0.7560 | 0.6042 | 0.6337 |
| Live LLM HyDE Dense (gemini-3.5-flash-lite) | 0.5590 | 0.8160 | 0.6880 | 0.7138 |
| BGE + MS-MARCO Fusion | 0.6100 | 0.8690 | 0.7079 | 0.7447 |
| Live LLM HyDE + MS-MARCO (gemini-3.5-flash-lite) | 0.6100 | 0.8690 | 0.7092 | 0.7459 |

## 1,000-Resample Paired Bootstrap Significance Tests (`nDCG@10`)

| Comparison | Mean Delta | 95% Bootstrap CI | p-value | Sig (p<0.05) |
|---|---:|---:|---:|---|
| Live LLM HyDE Dense vs BGE Dense | +0.0730 | [+0.0212, +0.1279] | 0.0100 | True |
| Live LLM HyDE Dense vs Template HyDE Dense | +0.0801 | [+0.0261, +0.1370] | 0.0030 | True |
| Live LLM HyDE + MS-MARCO vs BGE + MS-MARCO | +0.0012 | [+0.0000, +0.0033] | 0.1219 | False |
