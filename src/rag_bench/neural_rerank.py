"""Neural CrossEncoder and ColBERT MaxSim reranking helpers for HybridRagIndex."""

from __future__ import annotations

import numpy as np

from rag_bench.models import Chunk, RetrievedChunk


def cross_encoder_rerank(
    *,
    query: str,
    chunks: list[Chunk],
    bm25: list[float],
    dense: list[float],
    top_k: int,
    cached_reranker: object | None,
) -> tuple[list[RetrievedChunk], object]:
    """Fuse RRF top pool with MS-MARCO CrossEncoder logits, returning updated reranker cache."""
    from rag_bench.neural_models import HuggingFaceCrossEncoder

    reranker = cached_reranker if cached_reranker is not None else HuggingFaceCrossEncoder()
    assert isinstance(reranker, HuggingFaceCrossEncoder)

    n = len(chunks)
    bm25_order = sorted(range(n), key=lambda i: (-bm25[i], chunks[i].chunk_id))
    dense_order = sorted(range(n), key=lambda i: (-dense[i], chunks[i].chunk_id))
    bm25_r = {idx: r + 1 for r, idx in enumerate(bm25_order)}
    dense_r = {idx: r + 1 for r, idx in enumerate(dense_order)}
    rrf = {i: (1.0 / (60.0 + bm25_r[i])) + (1.0 / (60.0 + dense_r[i])) for i in range(n)}
    top_pool = sorted(range(n), key=lambda i: (-rrf[i], chunks[i].chunk_id))[
        : max(top_k * 4, 40)
    ]
    cands = [
        RetrievedChunk(
            chunk=chunks[i],
            score=round(rrf[i], 5),
            bm25_score=round(bm25[i], 4),
            dense_score=round(dense[i], 4),
        )
        for i in top_pool
    ]
    raw_logits = reranker.score_pairs([(query, c.chunk.text) for c in cands])
    max_bm25 = max([c.bm25_score for c in cands] + [1e-6])
    fused: list[RetrievedChunk] = []
    for cand, logit in zip(cands, raw_logits, strict=True):
        ce_prob = float(1.0 / (1.0 + np.exp(-logit)))
        lex_norm = cand.bm25_score / max_bm25
        dense_norm = max(0.0, cand.dense_score)
        hybrid_sc = round(0.45 * ce_prob + 0.35 * lex_norm + 0.20 * dense_norm, 5)
        fused.append(
            cand.model_copy(
                update={
                    "score": hybrid_sc,
                    "rerank_score": round(logit, 4),
                }
            )
        )
    fused.sort(key=lambda x: -x.score)
    return fused[:top_k], reranker


def neural_colbert_rerank(
    *,
    query: str,
    chunks: list[Chunk],
    embedder: object,
    bm25: list[float],
    dense: list[float],
    rrf_scores: dict[int, float],
    top_k: int,
    cached_encoder: object | None,
) -> tuple[list[RetrievedChunk], object]:
    """Score RRF top pool via token-level Neural ColBERT MaxSim, returning updated encoder cache."""
    from rag_bench.neural_models import HuggingFaceBiEncoder, NeuralColBERTEncoder

    nc_enc: object
    if cached_encoder is None:
        shared_bi = embedder if isinstance(embedder, HuggingFaceBiEncoder) else None
        nc_enc = NeuralColBERTEncoder(bi_encoder=shared_bi)
    else:
        nc_enc = cached_encoder
    assert isinstance(nc_enc, NeuralColBERTEncoder)

    pool = sorted(range(len(chunks)), key=lambda i: (-rrf_scores[i], chunks[i].chunk_id))[
        : max(top_k * 4, 40)
    ]
    maxsim_map = nc_enc.score_candidates(query, pool, [ch.text for ch in chunks])
    max_ms = max(list(maxsim_map.values()) + [1e-6])
    max_bm25 = max([bm25[i] for i in pool] + [1e-6])
    scored_nc = sorted(
        pool,
        key=lambda i: (
            -(
                0.55 * (maxsim_map[i] / max_ms)
                + 0.25 * (bm25[i] / max_bm25)
                + 0.20 * max(0.0, dense[i])
            )
        ),
    )
    results = [
        RetrievedChunk(
            chunk=chunks[i],
            score=round(maxsim_map[i], 4),
            bm25_score=round(bm25[i], 4),
            dense_score=round(dense[i], 4),
            rerank_score=round(maxsim_map[i], 4),
        )
        for i in scored_nc[:top_k]
    ]
    return results, nc_enc


__all__ = ["cross_encoder_rerank", "neural_colbert_rerank"]
