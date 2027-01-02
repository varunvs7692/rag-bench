"""Pure lexical cross-term phrase/heading/bigram reranker with MMR diversification."""

from __future__ import annotations

import numpy as np

from rag_bench.models import Chunk, RetrievedChunk
from rag_bench.text_utils import tokenize


def cross_term_mmr_rerank(
    *,
    query: str,
    query_tokens: list[str],
    chunks: list[Chunk],
    chunk_tokens: list[list[str]],
    dense_matrix: np.ndarray,
    candidates: list[int],
    rrf_scores: dict[int, float],
    bm25_scores: list[float],
    dense_scores: list[float],
    top_k: int,
    mmr_lambda: float = 0.78,
) -> list[RetrievedChunk]:
    """Fine-grained phrase/heading/bigram reranker followed by MMR diversification."""
    q_lower = query.lower()
    q_set = set(query_tokens)
    q_bigrams = {(query_tokens[i], query_tokens[i + 1]) for i in range(len(query_tokens) - 1)}
    max_bm25 = max((bm25_scores[i] for i in candidates), default=1.0) or 1.0

    base_rel: dict[int, float] = {}
    for idx in candidates:
        ch = chunks[idx]
        c_tokens = chunk_tokens[idx]
        c_set = set(c_tokens)
        c_bigrams = {(c_tokens[i], c_tokens[i + 1]) for i in range(len(c_tokens) - 1)}
        heading_tokens = set(tokenize(f"{ch.title} {ch.heading_path}"))

        unigram_cov = len(q_set & c_set) / max(1, len(q_set))
        bigram_cov = len(q_bigrams & c_bigrams) / max(1, len(q_bigrams)) if q_bigrams else 0.0
        heading_cov = len(q_set & heading_tokens) / max(1, len(q_set))
        exact_phrase = 0.15 if len(q_lower) >= 6 and q_lower in ch.text.lower() else 0.0

        rel = (
            0.30 * (rrf_scores[idx] * 30.0)
            + 0.25 * (bm25_scores[idx] / max_bm25)
            + 0.20 * max(0.0, dense_scores[idx])
            + 0.15 * unigram_cov
            + 0.12 * bigram_cov
            + 0.10 * heading_cov
            + exact_phrase
        )
        base_rel[idx] = rel

    selected: list[int] = []
    pool = list(candidates)
    while pool and len(selected) < top_k:
        if not selected:
            best = max(pool, key=lambda i: base_rel[i])
        else:

            def _mmr(i: int) -> float:
                max_sim = max(
                    float(np.dot(dense_matrix[i], dense_matrix[s]))
                    for s in selected
                )
                return mmr_lambda * base_rel[i] - (1.0 - mmr_lambda) * max_sim

            best = max(pool, key=_mmr)
        selected.append(best)
        pool.remove(best)

    return [
        RetrievedChunk(
            chunk=chunks[idx],
            score=round(base_rel[idx], 5),
            bm25_score=round(bm25_scores[idx], 4),
            dense_score=round(dense_scores[idx], 4),
            rerank_score=round(base_rel[idx], 5),
        )
        for idx in selected
    ]


def compute_rrf_scores(
    chunks: list[Chunk],
    bm25: list[float],
    dense: list[float],
    *,
    graph_scores: list[float] | None = None,
    rrf_k: float = 60.0,
) -> dict[int, float]:
    """Compute Reciprocal Rank Fusion scores across BM25, dense, and optional graph rankings."""
    n = len(chunks)

    def _ranks(scores: list[float]) -> dict[int, int]:
        order = sorted(range(n), key=lambda i: (-scores[i], chunks[i].chunk_id))
        return {idx: r + 1 for r, idx in enumerate(order)}

    bm25_rank = _ranks(bm25)
    dense_rank = _ranks(dense)
    if graph_scores is not None:
        graph_rank = _ranks(graph_scores)
        return {
            i: (1.0 / (rrf_k + bm25_rank[i]))
            + (1.0 / (rrf_k + dense_rank[i]))
            + (0.8 / (rrf_k + graph_rank[i]))
            for i in range(n)
        }
    return {
        i: (1.0 / (rrf_k + bm25_rank[i])) + (1.0 / (rrf_k + dense_rank[i]))
        for i in range(n)
    }


__all__ = ["compute_rrf_scores", "cross_term_mmr_rerank"]
