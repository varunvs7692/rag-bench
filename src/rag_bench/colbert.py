"""ColBERT-style Late-Interaction Multi-Vector MaxSim scorer."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from rag_bench.models import Chunk
from rag_bench.text_utils import tokenize


class ColBERTMaxSimScorer:
    """Computes token-level multi-vector late-interaction MaxSim(Q, D) scores."""

    def __init__(self, chunks: list[Chunk], dim: int = 64) -> None:
        self.chunks = list(chunks)
        self.dim = dim
        self._char_vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), max_features=4096
        )
        self._svd: TruncatedSVD | None = None
        self._token_cache: dict[str, np.ndarray] = {}
        self._doc_token_mats: list[np.ndarray] = []
        self._build()

    def _encode_tokens(self, tokens: list[str]) -> np.ndarray:
        if not tokens:
            return np.zeros((1, self._out_dim()), dtype=np.float64)
        missing = [t for t in set(tokens) if t not in self._token_cache]
        if missing:
            tfidf = self._char_vec.transform(missing)
            vecs = self._svd.transform(tfidf) if self._svd is not None else tfidf.toarray()
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms = np.where(norms == 0.0, 1.0, norms)
            normed = np.asarray(vecs / norms, dtype=np.float64)
            for tok, vec in zip(missing, normed, strict=True):
                self._token_cache[tok] = vec
        return np.vstack([self._token_cache[t] for t in tokens])

    def _out_dim(self) -> int:
        if self._svd is not None:
            return int(self._svd.n_components)
        vocab = getattr(self._char_vec, "vocabulary_", {})
        return max(1, len(vocab))

    def _build(self) -> None:
        if not self.chunks:
            return
        all_tokens: list[str] = []
        chunk_tokens: list[list[str]] = []
        for ch in self.chunks:
            toks = tokenize(f"{ch.title} {ch.heading_path} {ch.text}")[:96]
            chunk_tokens.append(toks)
            all_tokens.extend(toks)

        unique_toks = sorted(set(all_tokens)) or ["empty"]
        mat = self._char_vec.fit_transform(unique_toks)
        n_tok, n_feat = mat.shape
        if n_tok >= 16 and n_feat >= 16:
            k = min(self.dim, n_tok - 1, n_feat - 1)
            self._svd = TruncatedSVD(n_components=k, random_state=42)
            self._svd.fit(mat)
        self._doc_token_mats = [self._encode_tokens(toks) for toks in chunk_tokens]

    def add_chunks(self, new_chunks: list[Chunk]) -> int:
        """Incrementally append new chunk token matrices without full SVD rebuild."""
        if not new_chunks:
            return 0
        existing_ids = {c.chunk_id for c in self.chunks}
        added: list[Chunk] = []
        for ch in new_chunks:
            if ch.chunk_id in existing_ids:
                continue
            existing_ids.add(ch.chunk_id)
            toks = tokenize(f"{ch.title} {ch.heading_path} {ch.text}")[:96]
            self.chunks.append(ch)
            self._doc_token_mats.append(self._encode_tokens(toks))
            added.append(ch)
        return len(added)

    def score_all(self, query: str) -> list[float]:
        """Score every chunk via mean MaxSim across query token vectors."""
        if not self.chunks:
            return []
        q_toks = [t for t in tokenize(query) if len(t) >= 2] or tokenize(query)
        if not q_toks:
            return [0.0] * len(self.chunks)
        q_mat = self._encode_tokens(q_toks)  # [M, D]

        scores: list[float] = []
        for d_mat in self._doc_token_mats:
            sim_matrix = q_mat @ d_mat.T  # [M, N]
            max_per_q_tok = sim_matrix.max(axis=1)
            scores.append(float(max_per_q_tok.mean()))
        return scores
