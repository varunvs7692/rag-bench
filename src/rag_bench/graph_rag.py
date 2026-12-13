"""Entity-relation Knowledge GraphRAG index using NetworkX Personalized PageRank."""

from __future__ import annotations

import re

import networkx as nx

from rag_bench.models import Chunk

DOMAIN_ENTITIES: tuple[str, ...] = (
    "postgresql",
    "mvcc",
    "jsonb",
    "autovacuum",
    "hnsw",
    "quantization",
    "kubernetes",
    "oauth",
    "pkce",
    "redis",
    "kafka",
    "fastapi",
    "rate_limit",
    "http_429",
    "eval",
    "lora",
    "pagedattention",
    "speculative",
    "opentelemetry",
    "mtls",
    "spiffe",
    "bm25",
    "rrf",
    "prompt_injection",
    "hitl",
    "docker",
    "sandbox",
    "cache",
)

ENTITY_ALIASES: dict[str, str] = {
    "postgres": "postgresql",
    "partial index": "postgresql",
    "jsonb_path_ops": "jsonb",
    "rate limiting": "rate_limit",
    "429": "http_429",
    "retry-after": "http_429",
    "pagedattention": "pagedattention",
    "kv cache": "pagedattention",
    "kv-cache": "pagedattention",
    "otel": "opentelemetry",
    "prompt injection": "prompt_injection",
    "human-in-the-loop": "hitl",
    "--network=none": "docker",
    "single-flight": "redis",
    "xfetch": "redis",
    "allkeys-lfu": "redis",
    "stampede": "redis",
    "async": "fastapi",
    "uvicorn": "fastapi",
    "event loop": "fastapi",
    "httpx": "fastapi",
}

ARCHITECTURAL_EDGES: tuple[tuple[str, str, str], ...] = (
    ("fastapi", "rate_limit", "ENFORCES"),
    ("rate_limit", "redis", "USES_LUA"),
    ("rate_limit", "http_429", "RETURNS"),
    ("opentelemetry", "prompt_injection", "AUDITS"),
    ("prompt_injection", "hitl", "GATED_BY"),
    ("prompt_injection", "docker", "CONTAINED_BY"),
    ("docker", "sandbox", "ISOLATES"),
    ("hnsw", "bm25", "FUSED_WITH"),
    ("bm25", "rrf", "RANKED_BY"),
    ("hnsw", "quantization", "COMPRESSED_BY"),
    ("lora", "eval", "VERIFIED_BY"),
    ("pagedattention", "fastapi", "SERVED_BY"),
    ("oauth", "mtls", "ZERO_TRUST"),
    ("mtls", "spiffe", "IDENTIFIED_BY"),
    ("kafka", "fastapi", "OFFLOADS_TO"),
)


def extract_entities(text: str) -> set[str]:
    """Extract canonical domain entities from text via normalized keyword & alias matching."""
    lower = text.lower()
    found: set[str] = set()
    for ent in DOMAIN_ENTITIES:
        if ent.replace("_", " ") in lower or ent in lower:
            found.add(ent)
    for alias, canon in ENTITY_ALIASES.items():
        if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", lower):
            found.add(canon)
    return found


class KnowledgeGraphIndex:
    """Multi-hop entity-chunk graph supporting Personalized PageRank retrieval."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = list(chunks)
        self.graph: nx.Graph = nx.Graph()
        self._chunk_entities: dict[str, set[str]] = {}
        self._build()

    def _build(self) -> None:
        for ent in DOMAIN_ENTITIES:
            self.graph.add_node(f"ent:{ent}", kind="entity")
        for src, dst, rel in ARCHITECTURAL_EDGES:
            self.graph.add_edge(f"ent:{src}", f"ent:{dst}", relation=rel, weight=1.5)

        for ch in self.chunks:
            self._index_chunk(ch)

    def _index_chunk(self, ch: Chunk) -> None:
        c_node = f"chunk:{ch.chunk_id}"
        self.graph.add_node(c_node, kind="chunk")
        ents = extract_entities(f"{ch.title} {ch.heading_path}\n{ch.text}")
        self._chunk_entities[ch.chunk_id] = ents
        for ent in ents:
            self.graph.add_edge(c_node, f"ent:{ent}", relation="MENTIONS", weight=1.0)
        ent_list = sorted(ents)
        for i, a in enumerate(ent_list):
            for b in ent_list[i + 1 :]:
                if not self.graph.has_edge(f"ent:{a}", f"ent:{b}"):
                    self.graph.add_edge(
                        f"ent:{a}", f"ent:{b}", relation="CO_OCCURS", weight=0.6
                    )

    def add_chunks(self, new_chunks: list[Chunk]) -> int:
        """Incrementally add new chunk nodes and edges in O(delta)."""
        added = 0
        for ch in new_chunks:
            if ch.chunk_id in self._chunk_entities:
                continue
            self.chunks.append(ch)
            self._index_chunk(ch)
            added += 1
        return added

    def score_chunks(self, query: str) -> dict[str, float]:
        """Compute Personalized PageRank multi-hop proximity scores for every chunk."""
        seed_ents = extract_entities(query)
        if not seed_ents or self.graph.number_of_nodes() == 0:
            return {ch.chunk_id: 0.0 for ch in self.chunks}

        personalization: dict[str, float] = {}
        weight = 1.0 / len(seed_ents)
        for ent in seed_ents:
            node = f"ent:{ent}"
            if node in self.graph:
                personalization[node] = weight

        if not personalization:
            return {ch.chunk_id: 0.0 for ch in self.chunks}

        pr: dict[str, float] = nx.pagerank(
            self.graph,
            alpha=0.82,
            personalization=personalization,
            weight="weight",
        )
        return {
            ch.chunk_id: round(float(pr.get(f"chunk:{ch.chunk_id}", 0.0)), 6)
            for ch in self.chunks
        }
