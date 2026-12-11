"""Anthropic-style Contextual Retrieval enrichment and HyDE query expansion."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from rag_bench.chunking import chunk_documents
from rag_bench.models import Chunk, ChunkingStrategy, Document


class VectorEncoder(Protocol):
    """Minimal dense encoder interface compatible with HybridRagIndex embedders."""

    def fit_transform(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...


def build_contextual_chunks(
    docs: list[Document],
    strategy: ChunkingStrategy = ChunkingStrategy.MARKDOWN,
    lead_chars: int = 160,
) -> list[Chunk]:
    """Prepend document-level title, section hierarchy, and abstract lead to every chunk.

    Follows Anthropic's Contextual Retrieval architecture so lexical BM25 and dense bi-encoders
    disambiguate pronouns and orphan subsections without losing fine-grained chunk precision.
    """
    raw_chunks = chunk_documents(docs, strategy=strategy)
    by_doc = {d.doc_id: d for d in docs}
    enriched: list[Chunk] = []

    for ch in raw_chunks:
        parent = by_doc.get(ch.doc_id)
        doc_lead = ""
        if parent is not None:
            compact = " ".join(parent.content.splitlines()).strip()
            doc_lead = compact[:lead_chars].rstrip()
        header = (
            f"[Context | Title: {ch.title} | Section: {ch.heading_path or 'root'} "
            f"| Summary: {doc_lead}]"
        )
        new_text = f"{header}\n{ch.text}"
        enriched.append(
            ch.model_copy(
                update={
                    "text": new_text,
                    "token_estimate": len(new_text.split()),
                }
            )
        )
    return enriched


def synthesize_hyde_passage(query: str) -> str:
    """Create a structured hypothetical reference passage for dense HyDE expansion."""
    cleaned = query.strip().rstrip("?")
    return (
        f"Technical verification note regarding {cleaned}. "
        f"Key evidence, causal mechanism, parameters, and empirical observations for: {cleaned}."
    )


def hyde_blend_query_vector(
    query: str,
    encoder: VectorEncoder,
    hypothetical_doc: str | None = None,
    query_weight: float = 0.65,
) -> np.ndarray:
    """Blend original query embedding with hypothetical answer embedding (HyDE)."""
    hyp = hypothetical_doc or synthesize_hyde_passage(query)
    q_vec = encoder.embed_query(query)
    h_vec = encoder.embed_query(hyp)
    blended: np.ndarray = query_weight * q_vec + (1.0 - query_weight) * h_vec
    norm = float(np.linalg.norm(blended))
    if norm > 0.0:
        blended = blended / norm
    return blended
