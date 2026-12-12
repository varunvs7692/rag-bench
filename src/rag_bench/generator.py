"""Grounded RAG pipeline combining retrieval, abstention gate, semantic cache, and judge."""

from __future__ import annotations

import re
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from rag_bench.cache import SemanticCache
from rag_bench.judge import verify_groundedness, verify_semantic_entailment
from rag_bench.local_llm import LocalNeuralGenerator
from rag_bench.models import (
    Citation,
    QueryResponse,
    RagSettings,
    RetrievalStrategy,
    RetrievedChunk,
)
from rag_bench.retrieval import HybridRagIndex, tokenize

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


class GroundedRagPipeline:
    """End-to-end RAG query engine with abstention guard, citation generation, and cache."""

    def __init__(
        self,
        index: HybridRagIndex,
        settings: RagSettings | None = None,
        cache: SemanticCache | None = None,
        min_support_overlap: float = 0.22,
    ) -> None:
        self.index = index
        self.settings = settings or RagSettings()
        self.cache = cache or SemanticCache(
            embedder=index.embedder,
            threshold=self.settings.cache_threshold,
            ttl_sec=self.settings.cache_ttl_sec,
            max_entries=self.settings.cache_max_entries,
        )
        self.min_support_overlap = min_support_overlap

    def _sufficient_evidence(self, query: str, retrieved: list[RetrievedChunk]) -> bool:
        if not retrieved:
            return False
        q_tokens = {t for t in tokenize(query) if len(t) >= 3}
        if not q_tokens:
            return False
        top_text = " ".join(r.chunk.text for r in retrieved[:3])
        c_tokens = set(tokenize(top_text))
        overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
        best_bm25 = max(r.bm25_score for r in retrieved[:3])
        best_dense = max(r.dense_score for r in retrieved[:3])
        return overlap >= self.min_support_overlap and (best_bm25 >= 1.2 or best_dense >= 0.25)

    def _extractive_grounded_answer(
        self, query: str, retrieved: list[RetrievedChunk]
    ) -> tuple[str, list[Citation]]:
        """Synthesize concise extractive multi-chunk answer strictly grounded in retrieved text."""
        q_tokens = {t for t in tokenize(query) if len(t) >= 2}
        scored_sents: list[tuple[float, str, RetrievedChunk]] = []

        for rank, item in enumerate(retrieved[:4]):
            raw_lines = [
                ln.strip()
                for ln in _SENTENCE_SPLIT_RE.split(item.chunk.text)
                if ln.strip() and not ln.strip().startswith("[")
            ]
            for sent in raw_lines:
                s_toks = set(tokenize(sent))
                if len(s_toks) < 4:
                    continue
                cov = len(q_tokens & s_toks) / max(1, len(q_tokens))
                if cov < 0.12 and rank > 0:
                    continue
                rank_bonus = 0.08 / (rank + 1)
                scored_sents.append((cov + rank_bonus, sent, item))

        scored_sents.sort(key=lambda x: -x[0])
        chosen: list[str] = []
        seen_sents: set[str] = set()
        cited_map: dict[str, RetrievedChunk] = {}

        for _sc, sent, item in scored_sents:
            norm = sent.lower()
            if norm in seen_sents:
                continue
            seen_sents.add(norm)
            clean = sent.rstrip(".")
            chosen.append(f"{clean} [{item.chunk.chunk_id}].")
            cited_map[item.chunk.chunk_id] = item
            if len(chosen) >= 3:
                break

        if not chosen and retrieved:
            first = retrieved[0]
            snippet = first.chunk.text.splitlines()[-1][:200].rstrip(".")
            chosen.append(f"{snippet} [{first.chunk.chunk_id}].")
            cited_map[first.chunk.chunk_id] = first

        citations = [
            Citation(
                chunk_id=r.chunk.chunk_id,
                doc_id=r.chunk.doc_id,
                heading_path=r.chunk.heading_path,
                score=r.score,
                excerpt=r.chunk.text[:220],
            )
            for r in cited_map.values()
        ]
        return " ".join(chosen), citations

    async def _llm_grounded_answer(
        self, query: str, retrieved: list[RetrievedChunk]
    ) -> tuple[str, list[Citation]]:
        """Generate grounded answer with configured OpenAI-compatible model and citations."""
        if not self.settings.openai_api_key:
            return self._extractive_grounded_answer(query, retrieved)

        context_blocks = "\n\n".join(
            f"[{r.chunk.chunk_id}] ({r.chunk.heading_path})\n{r.chunk.text}" for r in retrieved[:5]
        )
        prompt = (
            "Answer the user question using ONLY the numbered context blocks below. "
            "Cite sources inline using exact bracket IDs like [doc_01#md_0]. "
            "If the context does not contain the answer, respond exactly with: "
            "'INSUFFICIENT_EVIDENCE'.\n\n"
            f"Context:\n{context_blocks}\n\nQuestion: {query}"
        )
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{self.settings.openai_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                json={
                    "model": self.settings.openai_model,
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            resp.raise_for_status()
            answer = resp.json()["choices"][0]["message"]["content"].strip()

        citations = [
            Citation(
                chunk_id=r.chunk.chunk_id,
                doc_id=r.chunk.doc_id,
                heading_path=r.chunk.heading_path,
                score=r.score,
                excerpt=r.chunk.text[:220],
            )
            for r in retrieved[:4]
        ]
        return answer, citations

    async def answer(
        self,
        query: str,
        strategy: RetrievalStrategy = RetrievalStrategy.HYBRID_RRF_RERANK,
        top_k: int = 5,
        use_cache: bool = True,
        use_local_llm: bool = False,
        semantic_judge: bool = False,
    ) -> QueryResponse:
        """Execute full RAG pipeline with semantic cache check, abstention, and verification."""
        started = time.perf_counter()
        eff_local_llm = use_local_llm or self.settings.provider == "local_hf"
        cache_tag = f"{strategy.value}|llm={int(eff_local_llm)}"
        if use_cache:
            cached, sim = self.cache.lookup(query, tag=cache_tag)
            if cached is not None:
                return cached.model_copy(
                    update={"latency_ms": round((time.perf_counter() - started) * 1000.0, 2)}
                )

        retrieved = self.index.retrieve(query=query, strategy=strategy, top_k=top_k)
        if not self._sufficient_evidence(query, retrieved):
            latency = round((time.perf_counter() - started) * 1000.0, 2)
            resp = QueryResponse(
                query=query,
                answer=(
                    "Insufficient evidence in the indexed knowledge base to answer this "
                    "question reliably without hallucinating."
                ),
                abstained=True,
                citations=[],
                faithfulness_score=1.0,
                latency_ms=latency,
                strategy=strategy.value,
            )
            if use_cache:
                self.cache.put(query, resp, tag=cache_tag)
            return resp

        if self.settings.provider == "openai" and self.settings.openai_api_key:
            answer_text, citations = await self._llm_grounded_answer(query, retrieved)
            abstained = "INSUFFICIENT_EVIDENCE" in answer_text
        elif use_local_llm or self.settings.provider == "local_hf":
            local_gen = LocalNeuralGenerator(model_name=self.settings.local_llm_model)
            answer_text, citations = local_gen.generate(query=query, retrieved=retrieved)
            abstained = False
        else:
            answer_text, citations = self._extractive_grounded_answer(query, retrieved)
            abstained = False

        report = (
            verify_semantic_entailment(answer=answer_text, retrieved=retrieved, abstained=abstained)
            if semantic_judge
            else verify_groundedness(
                answer=answer_text, retrieved=retrieved, citations=citations, abstained=abstained
            )
        )
        latency = round((time.perf_counter() - started) * 1000.0, 2)
        resp = QueryResponse(
            query=query,
            answer=answer_text,
            abstained=abstained,
            citations=citations,
            faithfulness_score=report.faithfulness_score,
            unsupported_claims=report.unsupported_claims,
            latency_ms=latency,
            strategy=strategy.value,
        )
        if use_cache:
            self.cache.put(query, resp, tag=cache_tag)
        return resp

    async def stream_answer(
        self,
        query: str,
        strategy: RetrievalStrategy = RetrievalStrategy.HYBRID_RRF_RERANK,
        top_k: int = 5,
        use_cache: bool = True,
        use_local_llm: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield step-by-step RAG telemetry events suitable for SSE streaming."""
        yield {"stage": "cache_check", "detail": f"Checking semantic cache for: {query[:60]}"}
        yield {
            "stage": "retrieve",
            "detail": f"Running {strategy.value} over {len(self.index.chunks)} chunks",
        }
        resp = await self.answer(
            query=query,
            strategy=strategy,
            top_k=top_k,
            use_cache=use_cache,
            use_local_llm=use_local_llm,
            semantic_judge=use_local_llm,
        )
        yield {
            "stage": "faithfulness_judge",
            "detail": (
                f"Faithfulness={resp.faithfulness_score:.2f} | "
                f"Citations={len(resp.citations)}"
            ),
        }
        yield {"stage": "complete", "response": resp.model_dump(mode="json")}
