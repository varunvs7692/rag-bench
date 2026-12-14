"""Anthropic-style Contextual Retrieval enrichment and HyDE query expansion."""

from __future__ import annotations

import time
from typing import Protocol

import httpx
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


def generate_llm_hyde_passage(
    query: str,
    api_key: str,
    base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/",
    model: str = "gemini-3.5-flash-lite",
    max_tokens: int = 160,
    timeout_sec: float = 30.0,
) -> str:
    """Generate a real scientific hypothetical abstract snippet via OpenAI-compat LLM."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    prompt = (
        "Write one concise scientific biomedical/technical abstract excerpt (2-3 sentences) "
        f"that would directly verify or refute this scientific claim:\nClaim: {query}"
    )
    payload = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": max_tokens,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a biomedical and scientific literature retriever writing dense "
                    "hypothetical evidence passages for dense retrieval expansion."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    for attempt in range(4):
        try:
            with httpx.Client(timeout=timeout_sec) as client:
                resp = client.post(url, json=payload, headers=headers)
            if resp.status_code in {429, 502, 503, 504} and attempt < 3:
                time.sleep(12.0 * (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            text = str(data["choices"][0]["message"]["content"]).strip()
            if text:
                return text
        except httpx.HTTPError:
            if attempt >= 3:
                raise
            time.sleep(8.0 * (attempt + 1))
    return synthesize_hyde_passage(query)
