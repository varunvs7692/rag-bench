"""Hybrid retrieval index: Okapi BM25 + SVD dense vectors + RRF + Cross-Term MMR Reranker."""

from __future__ import annotations

import math
from collections import Counter
from typing import Protocol

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from rag_bench.colbert import ColBERTMaxSimScorer
from rag_bench.graph_rag import KnowledgeGraphIndex
from rag_bench.models import Chunk, RetrievalStrategy, RetrievedChunk
from rag_bench.text_utils import tokenize as tokenize


class Embedder(Protocol):
    """Protocol for dense embedding providers (local SVD or external OpenAI embeddings)."""

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        """Fit corpus and return L2-normalized embedding matrix."""
        ...

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query into the same L2-normalized vector space."""
        ...


class LocalSemanticEmbedder:
    """Fast local semantic embedder using word+subword TF-IDF projected via TruncatedSVD."""

    def __init__(self, n_components: int = 96) -> None:
        self.n_components = n_components
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=8192,
        )
        self._svd: TruncatedSVD | None = None

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        """Build L2-normalized dense chunk vectors."""
        corpus = [t if t.strip() else "empty" for t in texts]
        tfidf = self._vectorizer.fit_transform(corpus)
        n_docs, n_feat = tfidf.shape
        if n_docs >= 4 and n_feat >= 8:
            k = min(self.n_components, n_docs - 1, n_feat - 1)
            self._svd = TruncatedSVD(n_components=k, random_state=42)
            mat = self._svd.fit_transform(tfidf)
        else:
            self._svd = None
            mat = tfidf.toarray()
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return np.asarray(mat / norms, dtype=np.float64)

    def embed_query(self, query: str) -> np.ndarray:
        """Project a query into the normalized semantic embedding space."""
        q_tfidf = self._vectorizer.transform([query or "empty"])
        vec = self._svd.transform(q_tfidf) if self._svd is not None else q_tfidf.toarray()
        vec = np.asarray(vec, dtype=np.float64).reshape(-1)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0.0 else vec

    def transform_incremental(self, texts: list[str]) -> np.ndarray:
        """Encode new chunks using the already-fitted TF-IDF + SVD projection."""
        if not texts:
            return np.zeros((0, 1), dtype=np.float64)
        if not hasattr(self._vectorizer, "vocabulary_"):
            return self.fit_transform(texts)
        corpus = [t if t.strip() else "empty" for t in texts]
        tfidf = self._vectorizer.transform(corpus)
        mat = self._svd.transform(tfidf) if self._svd is not None else tfidf.toarray()
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return np.asarray(mat / norms, dtype=np.float64)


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
        from rag_bench.neural_models import HuggingFaceCrossEncoder

        if self._cross_encoder is None:
            self._cross_encoder = HuggingFaceCrossEncoder()
        reranker = self._cross_encoder
        assert isinstance(reranker, HuggingFaceCrossEncoder)

        n = len(self.chunks)
        bm25_order = sorted(range(n), key=lambda i: (-bm25[i], self.chunks[i].chunk_id))
        dense_order = sorted(range(n), key=lambda i: (-dense[i], self.chunks[i].chunk_id))
        bm25_r = {idx: r + 1 for r, idx in enumerate(bm25_order)}
        dense_r = {idx: r + 1 for r, idx in enumerate(dense_order)}
        rrf = {i: (1.0 / (60.0 + bm25_r[i])) + (1.0 / (60.0 + dense_r[i])) for i in range(n)}
        top_pool = sorted(range(n), key=lambda i: (-rrf[i], self.chunks[i].chunk_id))[
            : max(top_k * 4, 40)
        ]
        cands = [
            RetrievedChunk(
                chunk=self.chunks[i],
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
        return fused[:top_k]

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
        from rag_bench.neural_models import HuggingFaceBiEncoder, NeuralColBERTEncoder

        if self._neural_colbert is None:
            shared_bi = (
                self.embedder if isinstance(self.embedder, HuggingFaceBiEncoder) else None
            )
            self._neural_colbert = NeuralColBERTEncoder(bi_encoder=shared_bi)
        nc_enc = self._neural_colbert
        assert isinstance(nc_enc, NeuralColBERTEncoder)

        rrf = self._compute_rrf_scores(bm25, dense)
        pool = sorted(range(len(self.chunks)), key=lambda i: (-rrf[i], self.chunks[i].chunk_id))[
            : max(top_k * 4, 40)
        ]
        maxsim_map = nc_enc.score_candidates(query, pool, [ch.text for ch in self.chunks])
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
        return [
            RetrievedChunk(
                chunk=self.chunks[i],
                score=round(maxsim_map[i], 4),
                bm25_score=round(bm25[i], 4),
                dense_score=round(dense[i], 4),
                rerank_score=round(maxsim_map[i], 4),
            )
            for i in scored_nc[:top_k]
        ]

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
