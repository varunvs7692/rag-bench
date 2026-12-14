"""Controlled Head-to-Head Evaluation: Heuristic Template HyDE vs Live Gemini LLM HyDE."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from rag_bench.beir_multi import (
    evaluate_index_per_query_ndcg,
    load_beir_dataset,
    paired_bootstrap_test,
    save_rag_research_section,
)
from rag_bench.beir_scifact import _ndcg_at_k
from rag_bench.contextual import (
    build_contextual_chunks,
    generate_llm_hyde_passage,
    hyde_blend_query_vector,
    synthesize_hyde_passage,
)
from rag_bench.models import ChunkingStrategy, EvalQuery, RetrievalStrategy, RetrievedChunk
from rag_bench.neural_models import HuggingFaceBiEncoder
from rag_bench.retrieval import HybridRagIndex


def _score_retrieved_queries(
    queries: list[EvalQuery],
    per_query_hits: list[list[RetrievedChunk]],
) -> tuple[list[float], float, float, float, float]:
    ndcgs: list[float] = []
    r1s: list[float] = []
    r10s: list[float] = []
    mrrs: list[float] = []
    for q, hits in zip(queries, per_query_hits, strict=True):
        ranked: list[str] = []
        for h in hits:
            if h.chunk.doc_id not in ranked:
                ranked.append(h.chunk.doc_id)
        rel = set(q.relevant_doc_ids)
        ndcgs.append(_ndcg_at_k(ranked, rel, 10))
        r1s.append(len(set(ranked[:1]) & rel) / max(1, len(rel)))
        r10s.append(len(set(ranked[:10]) & rel) / max(1, len(rel)))
        mrrs.append(
            next((1.0 / rank for rank, did in enumerate(ranked[:10], 1) if did in rel), 0.0)
        )
    return (
        ndcgs,
        round(float(np.mean(r1s)), 4),
        round(float(np.mean(r10s)), 4),
        round(float(np.mean(mrrs)), 4),
        round(float(np.mean(ndcgs)), 4),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Live LLM HyDE vs Template HyDE on BeIR/SciFact")
    parser.add_argument("--corpus-limit", type=int, default=0)
    parser.add_argument("--query-limit", type=int, default=50)
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument(
        "--base-url",
        default=os.getenv(
            "RAG_OPENAI_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta/openai/",
        ),
    )
    parser.add_argument("--throttle-sec", type=float, default=4.2)
    parser.add_argument("--out-json", default="results/llm_hyde_study.json")
    parser.add_argument("--out-md", default="results/llm_hyde_study.md")
    args = parser.parse_args()

    api_key = os.getenv("RAG_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set RAG_OPENAI_API_KEY or OPENAI_API_KEY before running LLM HyDE study."
        )

    docs, queries = load_beir_dataset(
        dataset_name="scifact",
        split="test",
        corpus_limit=args.corpus_limit,
        query_limit=args.query_limit,
    )
    chunks = build_contextual_chunks(docs, strategy=ChunkingStrategy.MARKDOWN)
    bi = HuggingFaceBiEncoder("BAAI/bge-small-en-v1.5", batch_size=24)
    idx = HybridRagIndex(chunks, embedder=bi)

    # Generate live LLM hypothetical abstracts sequentially with free-tier rate throttling
    llm_hyps: list[str] = []
    last_t = 0.0
    for q in queries:
        if args.throttle_sec > 0 and last_t > 0:
            gap = time.monotonic() - last_t
            if gap < args.throttle_sec:
                time.sleep(args.throttle_sec - gap)
        last_t = time.monotonic()
        llm_hyps.append(
            generate_llm_hyde_passage(
                q.query,
                api_key=api_key,
                base_url=args.base_url,
                model=args.model,
            )
        )

    tmpl_vecs = [
        hyde_blend_query_vector(q.query, bi, hypothetical_doc=synthesize_hyde_passage(q.query))
        for q in queries
    ]
    llm_vecs = [
        hyde_blend_query_vector(q.query, bi, hypothetical_doc=hyp)
        for q, hyp in zip(queries, llm_hyps, strict=True)
    ]

    bm25_pq = evaluate_index_per_query_ndcg(idx, queries, RetrievalStrategy.BM25)
    bge_pq = evaluate_index_per_query_ndcg(idx, queries, RetrievalStrategy.DENSE)
    ce_pq = evaluate_index_per_query_ndcg(idx, queries, RetrievalStrategy.NEURAL_BGE_CROSSENCODER)

    tmpl_dense_hits = [
        idx.retrieve_with_dense_vector(q.query, v, top_k=10, rerank=False)
        for q, v in zip(queries, tmpl_vecs, strict=True)
    ]
    llm_dense_hits = [
        idx.retrieve_with_dense_vector(q.query, v, top_k=10, rerank=False)
        for q, v in zip(queries, llm_vecs, strict=True)
    ]
    llm_ce_hits = [
        idx.retrieve_with_dense_vector(q.query, v, top_k=10, rerank=True)
        for q, v in zip(queries, llm_vecs, strict=True)
    ]

    tmpl_pq, tmpl_r1, tmpl_r10, tmpl_mrr, tmpl_ndcg = _score_retrieved_queries(
        queries, tmpl_dense_hits
    )
    llm_pq, llm_r1, llm_r10, llm_mrr, llm_ndcg = _score_retrieved_queries(
        queries, llm_dense_hits
    )
    llm_ce_pq, llm_ce_r1, llm_ce_r10, llm_ce_mrr, llm_ce_ndcg = _score_retrieved_queries(
        queries, llm_ce_hits
    )

    # Full arm summaries for BM25, BGE, BGE+CE on identical query slice
    bm25_hits = [idx.retrieve(q.query, RetrievalStrategy.BM25, top_k=10) for q in queries]
    bge_hits = [idx.retrieve(q.query, RetrievalStrategy.DENSE, top_k=10) for q in queries]
    ce_hits = [
        idx.retrieve(q.query, RetrievalStrategy.NEURAL_BGE_CROSSENCODER, top_k=10) for q in queries
    ]
    _, bm25_r1, bm25_r10, bm25_mrr, bm25_ndcg = _score_retrieved_queries(queries, bm25_hits)
    _, bge_r1, bge_r10, bge_mrr, bge_ndcg = _score_retrieved_queries(queries, bge_hits)
    _, ce_r1, ce_r10, ce_mrr, ce_ndcg = _score_retrieved_queries(queries, ce_hits)

    boot_llm_vs_bge = paired_bootstrap_test(bge_pq, llm_pq, n_resamples=1000, seed=42)
    boot_llm_vs_tmpl = paired_bootstrap_test(tmpl_pq, llm_pq, n_resamples=1000, seed=42)
    boot_llmce_vs_ce = paired_bootstrap_test(ce_pq, llm_ce_pq, n_resamples=1000, seed=42)

    arms = [
        {
            "arm": "Contextual BM25",
            "r1": bm25_r1,
            "r10": bm25_r10,
            "mrr10": bm25_mrr,
            "ndcg10": bm25_ndcg,
        },
        {
            "arm": "BGE Zero-Shot Dense",
            "r1": bge_r1,
            "r10": bge_r10,
            "mrr10": bge_mrr,
            "ndcg10": bge_ndcg,
        },
        {
            "arm": "Template HyDE Dense",
            "r1": tmpl_r1,
            "r10": tmpl_r10,
            "mrr10": tmpl_mrr,
            "ndcg10": tmpl_ndcg,
        },
        {
            "arm": f"Live LLM HyDE Dense ({args.model})",
            "r1": llm_r1,
            "r10": llm_r10,
            "mrr10": llm_mrr,
            "ndcg10": llm_ndcg,
        },
        {
            "arm": "BGE + MS-MARCO Fusion",
            "r1": ce_r1,
            "r10": ce_r10,
            "mrr10": ce_mrr,
            "ndcg10": ce_ndcg,
        },
        {
            "arm": f"Live LLM HyDE + MS-MARCO ({args.model})",
            "r1": llm_ce_r1,
            "r10": llm_ce_r10,
            "mrr10": llm_ce_mrr,
            "ndcg10": llm_ce_ndcg,
        },
    ]

    report = {
        "dataset": "scifact/test",
        "corpus_docs": len(docs),
        "num_queries": len(queries),
        "model": args.model,
        "arms": arms,
        "bootstrap_llm_hyde_vs_bge_dense": boot_llm_vs_bge.model_dump(mode="json"),
        "bootstrap_llm_hyde_vs_template_hyde": boot_llm_vs_tmpl.model_dump(mode="json"),
        "bootstrap_llm_hyde_ce_vs_bge_ce": boot_llmce_vs_ce.model_dump(mode="json"),
        "sample_hypothetical_snippet": llm_hyps[0][:240] if llm_hyps else "",
        "bm25_baseline_ndcg10": round(float(np.mean(bm25_pq)), 4),
    }

    repo_root = Path(__file__).resolve().parents[1]
    out_json = repo_root / args.out_json
    out_md = repo_root / args.out_md
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        f"# Live LLM HyDE Study (`scifact/test`, {len(docs)} Docs x {len(queries)} Queries)",
        "",
        f"- **Hypothetical Doc Generator:** `{args.model}` via `{args.base_url}`",
        "",
        "| Retrieval Arm | Recall@1 | Recall@10 | MRR@10 | nDCG@10 |",
        "|---|---:|---:|---:|---:|",
    ]
    for a in arms:
        row = (
            f"| {a['arm']} | {a['r1']:.4f} | {a['r10']:.4f} | "
            f"{a['mrr10']:.4f} | {a['ndcg10']:.4f} |"
        )
        md_lines.append(row)
    md_lines.extend(
        [
            "",
            "## 1,000-Resample Paired Bootstrap Significance Tests (`nDCG@10`)",
            "",
            "| Comparison | Mean Delta | 95% Bootstrap CI | p-value | Sig (p<0.05) |",
            "|---|---:|---:|---:|---|",
            (
                f"| Live LLM HyDE Dense vs BGE Dense | {boot_llm_vs_bge.mean_delta:+.4f} | "
                f"[{boot_llm_vs_bge.ci_95_low:+.4f}, {boot_llm_vs_bge.ci_95_high:+.4f}] | "
                f"{boot_llm_vs_bge.p_value:.4f} | {boot_llm_vs_bge.significant_p05} |"
            ),
            (
                f"| Live LLM HyDE Dense vs Template HyDE Dense | "
                f"{boot_llm_vs_tmpl.mean_delta:+.4f} | "
                f"[{boot_llm_vs_tmpl.ci_95_low:+.4f}, {boot_llm_vs_tmpl.ci_95_high:+.4f}] | "
                f"{boot_llm_vs_tmpl.p_value:.4f} | {boot_llm_vs_tmpl.significant_p05} |"
            ),
            (
                f"| Live LLM HyDE + MS-MARCO vs BGE + MS-MARCO | "
                f"{boot_llmce_vs_ce.mean_delta:+.4f} | "
                f"[{boot_llmce_vs_ce.ci_95_low:+.4f}, {boot_llmce_vs_ce.ci_95_high:+.4f}] | "
                f"{boot_llmce_vs_ce.p_value:.4f} | {boot_llmce_vs_ce.significant_p05} |"
            ),
        ]
    )
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    save_rag_research_section("llm_hyde", report)
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
