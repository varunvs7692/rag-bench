"""Embedding protocol and local TF-IDF + TruncatedSVD semantic embedder."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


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


__all__ = ["Embedder", "LocalSemanticEmbedder"]
