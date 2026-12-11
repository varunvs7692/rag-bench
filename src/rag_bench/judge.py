"""Automated claim-level faithfulness verifier and citation grounding scorer."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from rag_bench.models import Citation, RetrievedChunk
from rag_bench.retrieval import tokenize

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_LEADING_CITE_RE = re.compile(r"^((?:\[[a-zA-Z0-9_#-]+\]\s*)+)(.*)$")
_CITATION_REF_RE = re.compile(r"\[([a-zA-Z0-9_#-]+)\]")

_STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "is",
    "are",
    "to",
    "of",
    "in",
    "for",
    "with",
    "on",
    "by",
    "that",
    "this",
    "it",
    "as",
    "be",
    "from",
    "can",
    "when",
    "if",
    "use",
    "using",
}


class GroundednessReport(BaseModel):
    """Result of verifying answer claims against cited retrieval context."""

    faithfulness_score: float
    citation_precision: float
    supported_claims: int
    total_claims: int
    unsupported_claims: list[str] = Field(default_factory=list)


def _split_sentences(answer: str) -> list[str]:
    raw = [s.strip() for s in _SENTENCE_SPLIT_RE.split(answer.strip()) if s.strip()]
    merged: list[str] = []
    for piece in raw:
        m = _LEADING_CITE_RE.match(piece)
        if m and merged:
            cites, rest = m.group(1).strip(), m.group(2).strip()
            merged[-1] = f"{merged[-1]} {cites}"
            if rest:
                merged.append(rest)
        else:
            merged.append(piece)
    return merged


def verify_groundedness(
    answer: str,
    retrieved: list[RetrievedChunk],
    citations: list[Citation],
    abstained: bool = False,
) -> GroundednessReport:
    """Verify each claim sentence in `answer` against retrieved evidence chunks."""
    if abstained:
        return GroundednessReport(
            faithfulness_score=1.0,
            citation_precision=1.0,
            supported_claims=0,
            total_claims=0,
        )

    by_id = {r.chunk.chunk_id: r.chunk.text for r in retrieved}
    all_context_tokens = set(tokenize(" ".join(by_id.values()))) - _STOPWORDS

    sentences = _split_sentences(answer)
    if not sentences:
        return GroundednessReport(
            faithfulness_score=0.0,
            citation_precision=0.0,
            supported_claims=0,
            total_claims=0,
        )

    supported = 0
    unsupported: list[str] = []
    valid_refs = 0
    total_refs = 0

    for sent in sentences:
        refs = _CITATION_REF_RE.findall(sent)
        clean_sent = _CITATION_REF_RE.sub("", sent).strip()
        sent_tokens = set(tokenize(clean_sent)) - _STOPWORDS
        if not sent_tokens:
            supported += 1
            continue

        if refs:
            total_refs += len(refs)
            cited_text = " ".join(by_id.get(cid, "") for cid in refs)
            valid_refs += sum(1 for cid in refs if cid in by_id)
            evidence_tokens = (
                (set(tokenize(cited_text)) - _STOPWORDS) if cited_text else all_context_tokens
            )
        else:
            evidence_tokens = all_context_tokens

        overlap = len(sent_tokens & evidence_tokens) / max(1, len(sent_tokens))
        if overlap >= 0.40:
            supported += 1
        else:
            unsupported.append(sent)

    cited_ids = {c.chunk_id for c in citations}
    if total_refs == 0 and cited_ids:
        valid_refs = sum(1 for cid in cited_ids if cid in by_id)
        total_refs = len(cited_ids)

    faithfulness = round(supported / len(sentences), 4)
    cit_precision = round(valid_refs / total_refs, 4) if total_refs > 0 else 0.0
    return GroundednessReport(
        faithfulness_score=faithfulness,
        citation_precision=cit_precision,
        supported_claims=supported,
        total_claims=len(sentences),
        unsupported_claims=unsupported,
    )


def verify_semantic_entailment(
    answer: str,
    retrieved: list[RetrievedChunk],
    abstained: bool = False,
) -> GroundednessReport:
    """Fuse lexical grounding checks with MS-MARCO CrossEncoder semantic claim scoring."""
    base = verify_groundedness(
        answer=answer, retrieved=retrieved, citations=[], abstained=abstained
    )
    if abstained or base.total_claims == 0 or not retrieved:
        return base

    from rag_bench.neural_models import HuggingFaceCrossEncoder

    reranker = HuggingFaceCrossEncoder()
    context_text = " ".join(r.chunk.text[:260] for r in retrieved[:3])
    claims = [s.strip() for s in _SENTENCE_SPLIT_RE.split(answer.strip()) if s.strip()]
    pairs = [(_CITATION_REF_RE.sub("", c).strip(), context_text) for c in claims]
    raw_scores = reranker.score_pairs(pairs)
    entailed = sum(1 for sc in raw_scores if float(sc) > -1.0)
    semantic_ratio = entailed / max(1, len(claims))
    fused = round(0.5 * base.faithfulness_score + 0.5 * semantic_ratio, 4)
    return base.model_copy(update={"faithfulness_score": fused})
