"""Semantic vector response cache with cosine threshold, TTL expiration, and LRU eviction."""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from rag_bench.models import QueryResponse
from rag_bench.retrieval import Embedder


@dataclass
class _CacheEntry:
    query: str
    embedding: np.ndarray
    response: QueryResponse
    expires_at: float
    tag: str = ""


class SemanticCache:
    """In-memory semantic similarity cache tracking hit rate and similarity matches."""

    def __init__(
        self,
        embedder: Embedder,
        threshold: float = 0.90,
        ttl_sec: float = 3600.0,
        max_entries: int = 256,
    ) -> None:
        self.embedder = embedder
        self.threshold = threshold
        self.ttl_sec = ttl_sec
        self.max_entries = max_entries
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def _evict_expired(self, now: float) -> None:
        expired_keys = [k for k, v in self._entries.items() if now >= v.expires_at]
        for k in expired_keys:
            del self._entries[k]

    def lookup(self, query: str, tag: str = "") -> tuple[QueryResponse | None, float]:
        """Find highest-similarity unexpired cached response above threshold for `tag`."""
        now = time.monotonic()
        self._evict_expired(now)
        if not self._entries:
            self.misses += 1
            return None, 0.0

        q_vec = self.embedder.embed_query(query)
        best_key: str | None = None
        best_sim = -1.0
        for key, entry in self._entries.items():
            if entry.tag != tag:
                continue
            sim = float(np.dot(q_vec, entry.embedding))
            if sim > best_sim:
                best_sim = sim
                best_key = key

        if best_key is not None and best_sim >= self.threshold:
            self._entries.move_to_end(best_key)
            self.hits += 1
            cached = self._entries[best_key].response.model_copy(
                update={"cache_hit": True, "cache_similarity": round(best_sim, 4)}
            )
            return cached, round(best_sim, 4)

        self.misses += 1
        return None, round(max(0.0, best_sim), 4)

    def put(self, query: str, response: QueryResponse, tag: str = "") -> None:
        """Insert a query response into the semantic cache with LRU bounding."""
        now = time.monotonic()
        self._evict_expired(now)
        key = f"{tag}::{query.strip().lower()}"
        if key in self._entries:
            del self._entries[key]
        elif len(self._entries) >= self.max_entries:
            self._entries.popitem(last=False)
        emb = self.embedder.embed_query(query)
        self._entries[key] = _CacheEntry(
            query=query,
            embedding=emb,
            response=response,
            expires_at=now + self.ttl_sec,
            tag=tag,
        )

    def stats(self) -> dict[str, float | int]:
        """Return cache utilization metrics."""
        total = self.hits + self.misses
        return {
            "entries": len(self._entries),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total > 0 else 0.0,
        }
