"""Zero-network deterministic query router mapping query archetypes to retrieval strategies."""

from __future__ import annotations

import math
import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from rag_bench.models import RetrievalStrategy

QueryArchetype = Literal["exact_identifier", "multi_clause", "conceptual", "general"]

_CLAUSE_SEPARATORS = frozenset({"and", "vs", "vs.", "versus"})


def split_query_clauses(text: str) -> list[str]:
    """Split text into clauses on ';' and conjunction/comparison tokens in O(n) time."""
    clauses: list[str] = []
    for segment in text.split(";"):
        current: list[str] = []
        for token in segment.split():
            if token.lower() in _CLAUSE_SEPARATORS:
                if current:
                    clauses.append(" ".join(current))
                    current = []
            else:
                current.append(token)
        if current:
            clauses.append(" ".join(current))
    return clauses
_COMPARISON_RE = re.compile(
    r"\b(?:vs\.?|versus|compare|comparison|difference\s+between|trade-?offs?)\b",
    re.IGNORECASE,
)
_REDACTED_PLACEHOLDER_RE = re.compile(r"\[REDACTED_[A-Z_]+\]")
_QUOTED_EXACT_RE = re.compile(r"`[^`\s][^`]*`|\"[^\"\s][^\"]*\"")
_EXACT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("screaming_snake", re.compile(r"\b[A-Z][A-Z0-9]*_[A-Z0-9_]+\b")),
    ("snake_case", re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")),
    ("dotted_key", re.compile(r"\b[a-zA-Z0-9]+(?:\.[a-zA-Z0-9]+){2,}\b")),
    (
        "camel_case",
        re.compile(
            r"\b(?:[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+|[a-z][a-z0-9]+[A-Z][a-zA-Z0-9]*)\b"
        ),
    ),
    ("cli_flag", re.compile(r"(?<!\w)--[a-zA-Z0-9][a-zA-Z0-9_-]*")),
    ("code_id", re.compile(r"\b(?:CVE-\d{4}-\d{4,}|HTTP[_\s-]?\d{3}|0x[0-9a-fA-F]+)\b")),
    ("quoted_exact", _QUOTED_EXACT_RE),
)
_DEEP_CONCEPT_RE = re.compile(
    r"\b(?:why|explain|architecture|concept|conceptual|intuition|mental\s+model|"
    r"principles?|overview|mechanism|semantic|understand)\b",
    re.IGNORECASE,
)
_APPLIED_CONCEPT_RE = re.compile(
    r"\b(?:how\s+does|how\s+do|how\s+to|when\s+should|best\s+practices?|approach|strategy|design)\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-zA-Z0-9_./-]+")


class QueryRouteDecision(BaseModel):
    """Deterministic routing recommendation for a RAG query."""

    query: str
    strategy: RetrievalStrategy
    use_crag: bool = False
    archetype: QueryArchetype
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str
    signals: list[str] = Field(default_factory=list)

    @field_validator("confidence")
    @classmethod
    def _validate_finite_confidence(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError(f"confidence must be finite, got {value!r}")
        return round(float(value), 4)


def _detect_exact_signals(text: str) -> list[str]:
    cleaned = _REDACTED_PLACEHOLDER_RE.sub(" ", text)
    hits: list[str] = []
    for label, pattern in _EXACT_PATTERNS:
        if pattern.search(cleaned):
            hits.append(label)
    return hits


_VERSUS_RE = re.compile(r"\b(?:vs\.?|versus)\b", re.IGNORECASE)
_AND_RE = re.compile(r"\band\b", re.IGNORECASE)


def _clause_word_counts(text: str) -> list[int]:
    return [
        len(_WORD_RE.findall(part))
        for raw in split_query_clauses(text)
        if (part := raw.strip(" ?."))
    ]


def _has_multi_word_quote(text: str) -> bool:
    cleaned = _REDACTED_PLACEHOLDER_RE.sub(" ", text)
    return any(len(m.group(0)[1:-1].split()) >= 2 for m in _QUOTED_EXACT_RE.finditer(cleaned))


def _analyze_clauses(text: str) -> tuple[bool, bool, list[str]]:
    clause_text = _QUOTED_EXACT_RE.sub(" token ", _REDACTED_PLACEHOLDER_RE.sub(" ", text))
    counts = _clause_word_counts(clause_text)
    has_multiple = len(counts) >= 2
    has_semicolon = has_multiple and (";" in clause_text)
    has_comparison = bool(_COMPARISON_RE.search(clause_text))
    has_versus = has_multiple and bool(_VERSUS_RE.search(clause_text))
    substantive_count = sum(1 for count in counts if count >= 4)
    has_and = has_multiple and bool(_AND_RE.search(clause_text))
    has_multi_and = has_and and (substantive_count >= 2 or has_comparison)

    checks = (
        ("semicolon_clause", has_semicolon),
        ("comparison_keyword", has_comparison),
        ("versus_clause", has_versus),
        ("multi_clause_and", has_multi_and),
        ("crag_decomposable", substantive_count >= 2),
    )
    signals = [label for label, active in checks if active]
    is_multi_clause = has_semicolon or has_versus or has_multi_and
    use_crag = is_multi_clause and (substantive_count >= 2 or len(counts) >= 3 or has_semicolon)
    return is_multi_clause, use_crag, signals


def _route_multi_clause(
    text: str,
    use_crag: bool,
    clause_signals: list[str],
    exact_signals: list[str],
) -> QueryRouteDecision:
    signals = clause_signals + exact_signals
    if use_crag:
        return QueryRouteDecision(
            query=text,
            strategy=RetrievalStrategy.GRAPH_HYBRID_RRF,
            use_crag=True,
            archetype="multi_clause",
            confidence=0.90 if len(clause_signals) >= 2 else 0.85,
            reason=(
                "Multi-clause query with separable sub-questions; route to GraphRAG hybrid RRF "
                "with CRAG decomposition."
            ),
            signals=signals,
        )
    return QueryRouteDecision(
        query=text,
        strategy=RetrievalStrategy.GRAPH_HYBRID_RRF,
        use_crag=False,
        archetype="multi_clause",
        confidence=0.82 if "comparison_keyword" in clause_signals else 0.78,
        reason=(
            "Multi-clause or comparative query detected; route to GraphRAG hybrid RRF for "
            "cross-entity recall."
        ),
        signals=signals,
    )


def _route_exact_identifier(
    text: str,
    word_count: int,
    exact_signals: list[str],
) -> QueryRouteDecision:
    non_quote_signals = [sig for sig in exact_signals if sig != "quoted_exact"]
    dominates = (
        word_count <= 5
        or len(non_quote_signals) >= 2
        or _has_multi_word_quote(text)
    )
    if dominates:
        conf = min(0.94, 0.86 + 0.03 * max(0, len(exact_signals) - 1))
        return QueryRouteDecision(
            query=text,
            strategy=RetrievalStrategy.BM25,
            use_crag=False,
            archetype="exact_identifier",
            confidence=conf,
            reason=(
                "Exact-token or identifier-heavy query detected; route to BM25 for precise "
                "lexical matching."
            ),
            signals=exact_signals,
        )
    return QueryRouteDecision(
        query=text,
        strategy=RetrievalStrategy.HYBRID_RRF,
        use_crag=False,
        archetype="exact_identifier",
        confidence=0.82,
        reason=(
            "Natural-language query containing technical identifiers; route to Hybrid RRF "
            "to fuse BM25 exact match with semantic vectors."
        ),
        signals=exact_signals,
    )


def route_query(query: str) -> QueryRouteDecision:
    """Deterministically route a query to the most suitable retrieval strategy."""
    text = query.strip()
    if not text:
        return QueryRouteDecision(
            query="",
            strategy=RetrievalStrategy.HYBRID_RRF_RERANK,
            use_crag=False,
            archetype="general",
            confidence=0.50,
            reason="Empty query; defaulting to hybrid RRF with MMR reranking.",
            signals=[],
        )

    words = _WORD_RE.findall(text)
    word_count = len(words)
    exact_signals = _detect_exact_signals(text)
    is_multi_clause, use_crag, clause_signals = _analyze_clauses(text)

    if is_multi_clause:
        return _route_multi_clause(text, use_crag, clause_signals, exact_signals)

    if exact_signals:
        return _route_exact_identifier(text, word_count, exact_signals)

    if _DEEP_CONCEPT_RE.search(text):
        return QueryRouteDecision(
            query=text,
            strategy=RetrievalStrategy.COLBERT_MAXSIM,
            use_crag=False,
            archetype="conceptual",
            confidence=0.83 if word_count >= 7 else 0.78,
            reason=(
                "Conceptual or explanatory query detected; route to ColBERT MaxSim "
                "late-interaction retrieval."
            ),
            signals=["deep_conceptual"],
        )

    applied_match = _APPLIED_CONCEPT_RE.search(text)
    if applied_match or word_count >= 8:
        signals = ["applied_conceptual"] if applied_match else ["long_natural_language"]
        return QueryRouteDecision(
            query=text,
            strategy=RetrievalStrategy.HYBRID_RRF_RERANK,
            use_crag=False,
            archetype="conceptual",
            confidence=0.76,
            reason=(
                "Descriptive technical query detected; route to Hybrid RRF with cross-term "
                "MMR reranking."
            ),
            signals=signals,
        )

    return QueryRouteDecision(
        query=text,
        strategy=RetrievalStrategy.HYBRID_RRF_RERANK,
        use_crag=False,
        archetype="general",
        confidence=0.62,
        reason="General query with no strong routing cues; defaulting to Hybrid RRF + MMR rerank.",
        signals=[],
    )


__all__ = [
    "QueryArchetype",
    "QueryRouteDecision",
    "route_query",
]
