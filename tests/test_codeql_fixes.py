"""Regression tests for CodeQL security fixes in rag-bench."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi import HTTPException

from rag_bench.api import _confine_ingest_path
from rag_bench.crag import decompose_query
from rag_bench.router import route_query, split_query_clauses


def test_confine_ingest_path_blocks_escapes_and_prefix_collision(tmp_path: Path) -> None:
    allowed = tmp_path / "ingest"
    sub = allowed / "docs"
    sibling = tmp_path / "ingest_evil"
    sub.mkdir(parents=True)
    sibling.mkdir(parents=True)

    assert _confine_ingest_path("docs", allowed) == sub.resolve()
    assert _confine_ingest_path(str(sub), allowed) == sub.resolve()

    with pytest.raises(HTTPException) as exc_sib:
        _confine_ingest_path(str(sibling), allowed)
    assert exc_sib.value.status_code == 403

    with pytest.raises(HTTPException) as exc_trav:
        _confine_ingest_path("../ingest_evil", allowed)
    assert exc_trav.value.status_code == 403

    with pytest.raises(HTTPException) as exc_nul:
        _confine_ingest_path("docs\x00bad", allowed)
    assert exc_nul.value.status_code == 403


def test_split_query_clauses_linear_time_and_semantics() -> None:
    assert split_query_clauses("Compare BM25 and ColBERT MaxSim") == [
        "Compare BM25",
        "ColBERT MaxSim",
    ]
    assert split_query_clauses("A vs. B; C versus D") == ["A", "B", "C", "D"]
    assert split_query_clauses("hybrid;rerank") == ["hybrid", "rerank"]
    assert split_query_clauses("   ") == []
    assert decompose_query(
        "explain semantic chunking architecture and compare dense embedding recall rates"
    ) == [
        "explain semantic chunking architecture",
        "compare dense embedding recall rates",
    ]

    # Adversarial whitespace input must complete in linear time (no ReDoS backtracking).
    adversarial = "alpha" + (" " * 50_000) + "and" + (" " * 50_000) + "beta"
    start = time.perf_counter()
    result = split_query_clauses(adversarial)
    route_decision = route_query(adversarial)
    elapsed = time.perf_counter() - start
    assert result == ["alpha", "beta"]
    assert route_decision.strategy is not None
    assert elapsed < 0.5
