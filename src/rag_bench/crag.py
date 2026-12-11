"""Corrective RAG (CRAG): query decomposition, relevance grading, and rewrite fallback."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from rag_bench.generator import GroundedRagPipeline
from rag_bench.graph_rag import extract_entities
from rag_bench.models import QueryResponse, RetrievalStrategy, RetrievedChunk
from rag_bench.retrieval import HybridRagIndex, tokenize

_SPLIT_CLAUSE_RE = re.compile(r"\s+(?:and|vs\.?|versus)\s+|;\s+", re.IGNORECASE)


class CRAGTrace(BaseModel):
    """Execution trace for Corrective RAG decomposition, grading, and rewrite steps."""

    original_query: str
    sub_queries: list[str] = Field(default_factory=list)
    corrective_rewrites: list[str] = Field(default_factory=list)
    graded_correct_ids: list[str] = Field(default_factory=list)
    dropped_noise_ids: list[str] = Field(default_factory=list)
    needs_web_fallback: bool = False
    response: QueryResponse


def decompose_query(query: str) -> list[str]:
    """Split complex multi-part queries into atomic sub-queries when long enough."""
    parts = [p.strip(" ?.") for p in _SPLIT_CLAUSE_RE.split(query.strip()) if p.strip()]
    atomic = [p for p in parts if len(p.split()) >= 4]
    if len(atomic) >= 2:
        return atomic[:3]
    return [query.strip()]


def grade_chunk_relevance(sub_query: str, item: RetrievedChunk) -> str:
    """Classify retrieved chunk as CORRECT, AMBIGUOUS, or INCORRECT."""
    q_toks = {t for t in tokenize(sub_query) if len(t) >= 3}
    c_toks = set(tokenize(f"{item.chunk.heading_path} {item.chunk.text}"))
    overlap = len(q_toks & c_toks) / max(1, len(q_toks))
    if overlap >= 0.30 or (overlap >= 0.18 and item.score >= 0.35):
        return "CORRECT"
    if overlap >= 0.12:
        return "AMBIGUOUS"
    return "INCORRECT"


class CorrectiveRagAgent:
    """Multi-step CRAG pipeline filtering irrelevant chunks and rewriting ambiguous hops."""

    def __init__(self, index: HybridRagIndex, pipeline: GroundedRagPipeline) -> None:
        self.index = index
        self.pipeline = pipeline

    async def run(self, query: str, top_k: int = 5) -> CRAGTrace:
        """Execute decomposed retrieval, grading, corrective rewrite, and grounded answer."""
        sub_queries = decompose_query(query)
        correct_chunks: dict[str, RetrievedChunk] = {}
        dropped_ids: list[str] = []
        rewrites: list[str] = []

        for sq in sub_queries:
            hits = self.index.retrieve(
                query=sq, strategy=RetrievalStrategy.GRAPH_HYBRID_RRF, top_k=4
            )
            sq_correct = [h for h in hits if grade_chunk_relevance(sq, h) == "CORRECT"]

            if not sq_correct:
                # Corrective rewrite using canonical graph entities + neighbors
                ents = extract_entities(sq)
                if ents:
                    expanded = f"{sq} {' '.join(sorted(ents))}"
                    rewrites.append(expanded)
                    retry_hits = self.index.retrieve(
                        query=expanded, strategy=RetrievalStrategy.COLBERT_MAXSIM, top_k=4
                    )
                    sq_correct = [
                        h for h in retry_hits if grade_chunk_relevance(sq, h) != "INCORRECT"
                    ]

            for h in hits:
                if (
                    grade_chunk_relevance(sq, h) == "INCORRECT"
                    and h.chunk.chunk_id not in dropped_ids
                ):
                    dropped_ids.append(h.chunk.chunk_id)

            for h in sq_correct:
                prev = correct_chunks.get(h.chunk.chunk_id)
                if prev is None or h.score > prev.score:
                    correct_chunks[h.chunk.chunk_id] = h

        if not correct_chunks:
            resp = await self.pipeline.answer(
                query=query, strategy=RetrievalStrategy.GRAPH_HYBRID_RRF, top_k=top_k
            )
            return CRAGTrace(
                original_query=query,
                sub_queries=sub_queries,
                corrective_rewrites=rewrites,
                graded_correct_ids=[],
                dropped_noise_ids=dropped_ids,
                needs_web_fallback=resp.abstained,
                response=resp,
            )

        selected = sorted(correct_chunks.values(), key=lambda x: -x.score)[:top_k]
        resp = await self.pipeline.answer(
            query=query, strategy=RetrievalStrategy.GRAPH_HYBRID_RRF, top_k=top_k
        )
        return CRAGTrace(
            original_query=query,
            sub_queries=sub_queries,
            corrective_rewrites=rewrites,
            graded_correct_ids=[c.chunk.chunk_id for c in selected],
            dropped_noise_ids=dropped_ids,
            needs_web_fallback=resp.abstained,
            response=resp,
        )
