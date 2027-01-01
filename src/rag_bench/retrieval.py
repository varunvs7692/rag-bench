"""Hybrid retrieval index: Okapi BM25 + SVD dense vectors + RRF + Cross-Term MMR Reranker."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from rag_bench.colbert import ColBERTMaxSimScorer
from rag_bench.embedder import Embedder as Embedder
from rag_bench.embedder import LocalSemanticEmbedder as LocalSemanticEmbedder
from rag_bench.graph_rag import KnowledgeGraphIndex
from rag_bench.models import Chunk, RetrievalStrategy, RetrievedChunk
from rag_bench.neural_rerank import cross_encoder_rerank, neural_colbert_rerank
from rag_bench.text_utils import tokenize as tokenize


class HybridRagIndex:
    """Indexes chunks for BM25, Dense, Hybrid RRF, GraphRAG PageRank, and MMR Reranking."""

    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None) -> None:
        self.chunks = list(chunks)
        self.embedder = embedder or LocalSemanticEmbedder()
        self.knowledge_graph = KnowledgeGraphIndex(self.chunks)
        self.colbert_scorer = ColBERTMaxSimScorer(self.chunks)
        self._cross_encoder: object | None = None
        self._neural_colbert: object | None = None
        self._tokens: list[list[str]] = []
        self._tfs: list[Counter[str]] = []
        self._df: Counter[str] = Counter()
        self._avgdl: float = 1.0
        self._dense_matrix: np.ndarray = np.zeros((0, 1), dtype=np.float64)
        self._build()

    def _build(self) -> None:
        if not self.chunks:
            return
        texts: list[str] = []
        for ch in self.chunks:
            enriched = f"{ch.title} {ch.heading_path}\n{ch.text}"
            toks = tokenize(enriched)
            self._tokens.append(toks)
            self._tfs.append(Counter(toks))
            for t in set(toks):
                self._df[t] += 1
            texts.append(enriched)
        self._avgdl = sum(len(t) for t in self._tokens) / max(1, len(self._tokens))
        self._dense_matrix = self.embedder.fit_transform(texts)

    def add_documents(self, new_chunks: list[Chunk]) -> int:
        """Incrementally append new chunks (O(delta) BM25 + dense vector update, zero rebuild)."""
        if not new_chunks:
            return 0
        existing_ids = {ch.chunk_id for ch in self.chunks}
        fresh: list[Chunk] = []
        texts: list[str] = []
        for ch in new_chunks:
            if ch.chunk_id in existing_ids:
                continue
            existing_ids.add(ch.chunk_id)
            enriched = f"{ch.title} {ch.heading_path}\n{ch.text}"
            toks = tokenize(enriched)
            self._tokens.append(toks)
            self._tfs.append(Counter(toks))
            for t in set(toks):
                self._df[t] += 1
            texts.append(enriched)
            fresh.append(ch)
        if not fresh:
            return 0

        was_empty = len(self.chunks) == 0
        self.chunks.extend(fresh)
        self._avgdl = sum(len(t) for t in self._tokens) / max(1, len(self._tokens))

        if was_empty:
            self._dense_matrix = self.embedder.fit_transform(texts)
        else:
            inc_fn = getattr(self.embedder, "transform_incremental", None)
            if callable(inc_fn):
                new_mat = np.asarray(inc_fn(texts), dtype=np.float64)
            else:
                new_mat = np.vstack([self.embedder.embed_query(t) for t in texts])
            self._dense_matrix = np.vstack([self._dense_matrix, new_mat])

        self.knowledge_graph.add_chunks(fresh)
        self.colbert_scorer.add_chunks(fresh)
        return len(fresh)

    def _bm25_scores(
        self, query_tokens: list[str], k1: float = 1.5, b: float = 0.75
    ) -> list[float]:
        n_docs = len(self.chunks)
        scores: list[float] = []
        for idx, toks in enumerate(self._tokens):
            dl = max(1, len(toks))
            tf_map = self._tfs[idx]
            s = 0.0
            for term in query_tokens:
                df = self._df.get(term, 0)
                if df == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                tf = tf_map.get(term, 0)
                if tf > 0:
                    denom = tf + k1 * (1.0 - b + b * (dl / self._avgdl))
                    s += idf * ((tf * (k1 + 1.0)) / denom)
            scores.append(s)
        return scores

    def _dense_scores(self, query: str) -> list[float]:
        if len(self.chunks) == 0:
            return []
        q_vec = self.embedder.embed_query(query)
        sims = self._dense_matrix @ q_vec
        return [float(x) for x in sims]

    def _cross_term_rerank(
        self,
        query: str,
        query_tokens: list[str],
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
            ch = self.chunks[idx]
            c_tokens = self._tokens[idx]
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
                        float(np.dot(self._dense_matrix[i], self._dense_matrix[s]))
                        for s in selected
                    )
                    return mmr_lambda * base_rel[i] - (1.0 - mmr_lambda) * max_sim

                best = max(pool, key=_mmr)
            selected.append(best)
            pool.remove(best)

        return [
            RetrievedChunk(
                chunk=self.chunks[idx],
                score=round(base_rel[idx], 5),
                bm25_score=round(bm25_scores[idx], 4),
                dense_score=round(dense_scores[idx], 4),
                rerank_score=round(base_rel[idx], 5),
            )
            for idx in selected
        ]

    def _neural_cross_encoder_rerank(
        self,
        *,
        query: str,
        bm25: list[float],
        dense: list[float],
        top_k: int,
    ) -> list[RetrievedChunk]:
        results, reranker = cross_encoder_rerank(
            query=query,
            chunks=self.chunks,
            bm25=bm25,
            dense=dense,
            top_k=top_k,
            cached_reranker=self._cross_encoder,
        )
        self._cross_encoder = reranker
        return results

    def _rank_indices(self, scores: list[float]) -> list[int]:
        return sorted(range(len(self.chunks)), key=lambda i: (-scores[i], self.chunks[i].chunk_id))

    def _compute_rrf_scores(
        self,
        bm25: list[float],
        dense: list[float],
        *,
        graph_query: str | None = None,
        rrf_k: float = 60.0,
    ) -> dict[int, float]:
        n = len(self.chunks)
        bm25_rank = {idx: r + 1 for r, idx in enumerate(self._rank_indices(bm25))}
        dense_rank = {idx: r + 1 for r, idx in enumerate(self._rank_indices(dense))}
        if graph_query is not None:
            graph_map = self.knowledge_graph.score_chunks(graph_query)
            graph_scores = [graph_map.get(self.chunks[i].chunk_id, 0.0) for i in range(n)]
            graph_rank = {idx: r + 1 for r, idx in enumerate(self._rank_indices(graph_scores))}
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

    def _retrieve_neural_colbert(
        self,
        *,
        query: str,
        bm25: list[float],
        dense: list[float],
        top_k: int,
    ) -> list[RetrievedChunk]:
        results, encoder = neural_colbert_rerank(
            query=query,
            chunks=self.chunks,
            embedder=self.embedder,
            bm25=bm25,
            dense=dense,
            rrf_scores=self._compute_rrf_scores(bm25, dense),
            top_k=top_k,
            cached_encoder=self._neural_colbert,
        )
        self._neural_colbert = encoder
        return results

    def _retrieve_rrf_or_rerank(
        self,
        *,
        query: str,
        q_tokens: list[str],
        strategy: RetrievalStrategy,
        bm25: list[float],
        dense: list[float],
        top_k: int,
    ) -> list[RetrievedChunk]:
        graph_q = query if strategy == RetrievalStrategy.GRAPH_HYBRID_RRF else None
        rrf_scores = self._compute_rrf_scores(bm25, dense, graph_query=graph_q)
        order = sorted(
            range(len(self.chunks)), key=lambda i: (-rrf_scores[i], self.chunks[i].chunk_id)
        )
        if strategy == RetrievalStrategy.HYBRID_RRF:
            return [
                RetrievedChunk(
                    chunk=self.chunks[i],
                    score=round(rrf_scores[i], 5),
                    bm25_score=round(bm25[i], 4),
                    dense_score=round(dense[i], 4),
                )
                for i in order[:top_k]
            ]
        candidate_pool = order[: max(top_k * 3, 15)]
        return self._cross_term_rerank(
            query=query,
            query_tokens=q_tokens,
            candidates=candidate_pool,
            rrf_scores=rrf_scores,
            bm25_scores=bm25,
            dense_scores=dense,
            top_k=top_k,
        )

    def retrieve(
        self,
        query: str,
        strategy: RetrievalStrategy = RetrievalStrategy.HYBRID_RRF_RERANK,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k ranked chunks using the requested strategy."""
        if not self.chunks:
            return []

        q_tokens = tokenize(query)
        bm25 = self._bm25_scores(q_tokens)
        dense = self._dense_scores(query)

        if strategy == RetrievalStrategy.BM25:
            order = self._rank_indices(bm25)
            return [
                RetrievedChunk(
                    chunk=self.chunks[i],
                    score=round(bm25[i], 4),
                    bm25_score=round(bm25[i], 4),
                )
                for i in order[:top_k]
            ]

        if strategy == RetrievalStrategy.DENSE:
            order = self._rank_indices(dense)
            return [
                RetrievedChunk(
                    chunk=self.chunks[i],
                    score=round(dense[i], 4),
                    dense_score=round(dense[i], 4),
                )
                for i in order[:top_k]
            ]

        if strategy == RetrievalStrategy.COLBERT_MAXSIM:
            colbert = self.colbert_scorer.score_all(query)
            order = self._rank_indices(colbert)
            return [
                RetrievedChunk(
                    chunk=self.chunks[i],
                    score=round(colbert[i], 5),
                    bm25_score=round(bm25[i], 4),
                    dense_score=round(dense[i], 4),
                    rerank_score=round(colbert[i], 5),
                )
                for i in order[:top_k]
            ]

        if strategy == RetrievalStrategy.NEURAL_COLBERT_MAXSIM:
            return self._retrieve_neural_colbert(
                query=query, bm25=bm25, dense=dense, top_k=top_k
            )

        if strategy in (
            RetrievalStrategy.NEURAL_BGE_CROSSENCODER,
            RetrievalStrategy.CONTEXTUAL_HYDE_CROSSENCODER,
        ):
            eff_dense = dense
            if strategy == RetrievalStrategy.CONTEXTUAL_HYDE_CROSSENCODER:
                from rag_bench.contextual import hyde_blend_query_vector

                q_hyde = hyde_blend_query_vector(query, self.embedder)
                sims = self._dense_matrix @ q_hyde
                eff_dense = [float(s) for s in sims]

            return self._neural_cross_encoder_rerank(
                query=query,
                bm25=bm25,
                dense=eff_dense,
                top_k=top_k,
            )

        return self._retrieve_rrf_or_rerank(
            query=query,
            q_tokens=q_tokens,
            strategy=strategy,
            bm25=bm25,
            dense=dense,
            top_k=top_k,
        )

    def retrieve_with_dense_vector(
        self,
        query: str,
        q_vec: np.ndarray,
        top_k: int = 10,
        rerank: bool = False,
    ) -> list[RetrievedChunk]:
        """Retrieve using an external dense query vector (e.g. LLM HyDE) with optional rerank."""
        if not self.chunks:
            return []
        q_tokens = tokenize(query)
        bm25 = self._bm25_scores(q_tokens)
        sims = self._dense_matrix @ q_vec
        dense = [float(s) for s in sims]
        if rerank:
            return self._neural_cross_encoder_rerank(
                query=query,
                bm25=bm25,
                dense=dense,
                top_k=top_k,
            )
        order = sorted(range(len(self.chunks)), key=lambda i: (-dense[i], self.chunks[i].chunk_id))
        return [
            RetrievedChunk(
                chunk=self.chunks[i],
                score=round(dense[i], 4),
                bm25_score=round(bm25[i], 4),
                dense_score=round(dense[i], 4),
            )
            for i in order[:top_k]
        ]
