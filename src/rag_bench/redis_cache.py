"""Distributed Redis semantic response cache with TTL and cosine matching."""

from __future__ import annotations

import json
import uuid

import numpy as np

from rag_bench.models import QueryResponse
from rag_bench.retrieval import Embedder


class RedisSemanticCache:
    """Redis-backed semantic vector cache for multi-worker FastAPI deployments."""

    def __init__(
        self,
        redis_url: str,
        embedder: Embedder,
        threshold: float = 0.90,
        ttl_sec: float = 3600.0,
        max_scan: int = 200,
        prefix: str = "ragbench:cache:",
    ) -> None:
        import redis

        self.client = redis.Redis.from_url(redis_url, decode_responses=True)
        self.embedder = embedder
        self.threshold = threshold
        self.ttl_sec = int(ttl_sec)
        self.max_scan = max_scan
        self.prefix = prefix

    def lookup(self, query: str, tag: str = "") -> tuple[QueryResponse | None, float]:
        """Search active Redis cache entries matching `tag` by cosine similarity."""
        q_vec = self.embedder.embed_query(query)
        best_sim = -1.0
        best_payload: str | None = None

        keys = list(self.client.scan_iter(match=f"{self.prefix}entry:*", count=self.max_scan))
        for key in keys[: self.max_scan]:
            raw = self.client.get(key)
            if not raw:
                continue
            item = json.loads(raw)
            if item.get("tag", "") != tag:
                continue
            emb = np.asarray(item["embedding"], dtype=np.float64)
            if emb.shape != q_vec.shape:
                continue
            sim = float(np.dot(q_vec, emb))
            if sim > best_sim:
                best_sim = sim
                best_payload = item["response"]

        if best_payload is not None and best_sim >= self.threshold:
            self.client.incr(f"{self.prefix}hits")
            resp = QueryResponse.model_validate_json(best_payload).model_copy(
                update={"cache_hit": True, "cache_similarity": round(best_sim, 4)}
            )
            return resp, round(best_sim, 4)

        self.client.incr(f"{self.prefix}misses")
        return None, round(max(0.0, best_sim), 4)

    def put(self, query: str, response: QueryResponse, tag: str = "") -> None:
        """Persist query embedding and serialized response into Redis with TTL."""
        emb = self.embedder.embed_query(query)
        entry_id = uuid.uuid4().hex[:12]
        payload = json.dumps(
            {
                "query": query,
                "tag": tag,
                "embedding": emb.tolist(),
                "response": response.model_dump_json(),
            }
        )
        self.client.set(f"{self.prefix}entry:{entry_id}", payload, ex=max(1, self.ttl_sec))

    def stats(self) -> dict[str, float | int]:
        """Return distributed cache hit/miss counters."""
        hits = int(self.client.get(f"{self.prefix}hits") or 0)
        misses = int(self.client.get(f"{self.prefix}misses") or 0)
        total = hits + misses
        entries = len(list(self.client.scan_iter(match=f"{self.prefix}entry:*", count=500)))
        return {
            "entries": entries,
            "hits": hits,
            "misses": misses,
            "hit_rate": round(hits / total, 4) if total > 0 else 0.0,
        }
