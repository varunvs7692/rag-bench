"""Tests for rag-bench v6 research suite: incremental index, contrastive BGE, BEIR, NLI."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag_bench.api import create_app
from rag_bench.beir_multi import (
    MultiBeirArmSummary,
    check_eval_regression_gate,
    run_multi_beir_benchmark,
)
from rag_bench.chunking import chunk_documents
from rag_bench.contrastive_finetune import finetune_bge_contrastive, mine_bm25_hard_negatives
from rag_bench.corpus import get_sample_corpus
from rag_bench.judge import evaluate_judge_calibration
from rag_bench.models import Chunk, Document, EvalQuery, RagSettings, RetrievalStrategy
from rag_bench.retrieval import HybridRagIndex


def test_incremental_add_documents_o_delta() -> None:
    docs = get_sample_corpus()[:3]
    chunks = chunk_documents(docs)
    idx = HybridRagIndex(chunks)
    initial_n = len(idx.chunks)
    initial_shape = idx._dense_matrix.shape

    new_chunk = Chunk(
        chunk_id="inc_doc_99#0",
        doc_id="inc_doc_99",
        title="Triton FlashAttention Kernel Guide",
        heading_path="GPU > Kernels",
        text=(
            "Online softmax tiles HNSW quantization attention blocks inside SRAM "
            "to reduce latency and memory traffic across vector scans."
        ),
        token_estimate=20,
    )
    added = idx.add_documents([new_chunk])
    assert added == 1
    assert len(idx.chunks) == initial_n + 1
    assert idx._dense_matrix.shape == (initial_shape[0] + 1, initial_shape[1])

    # Duplicate chunk should be ignored cleanly
    assert idx.add_documents([new_chunk]) == 0

    for strat in (
        RetrievalStrategy.BM25,
        RetrievalStrategy.DENSE,
        RetrievalStrategy.HYBRID_RRF,
        RetrievalStrategy.COLBERT_MAXSIM,
    ):
        q_inc = "online softmax tiles SRAM quantization latency"
        hits = idx.retrieve(q_inc, strategy=strat, top_k=3)
        assert hits and any(h.chunk.doc_id == "inc_doc_99" for h in hits)

    # Pure lexical BM25 & ColBERT also rank unseen OOV terms top-1 immediately
    bm25_oov = idx.retrieve("online softmax SRAM", strategy=RetrievalStrategy.BM25, top_k=1)
    assert bm25_oov and bm25_oov[0].chunk.doc_id == "inc_doc_99"


def test_mine_bm25_hard_negatives_and_leakage_guard() -> None:
    corpus = [
        Document(doc_id="d1", title="Aspirin Study", content="Aspirin reduces fever safely."),
        Document(doc_id="d2", title="Aspirin Platelet", content="Aspirin inhibits platelet COX1."),
        Document(doc_id="d3", title="Coffee Intake", content="Espresso raises alert focus."),
    ]
    q_ok = EvalQuery(query_id="tr_1", query="aspirin fever treatment", relevant_doc_ids=["d1"])
    triples = mine_bm25_hard_negatives([q_ok], corpus, exclude_query_ids={"te_1"})
    assert len(triples) == 1
    assert triples[0].positive_text.startswith("Aspirin Study")
    assert "Aspirin Study" not in triples[0].hard_negative_text

    with pytest.raises(ValueError, match="Leakage"):
        mine_bm25_hard_negatives([q_ok], corpus, exclude_query_ids={"tr_1"})


def test_lexical_calibration_and_regression_gate() -> None:
    cal = evaluate_judge_calibration(backend="lexical")
    assert cal.num_cases == 16
    assert 0.0 <= cal.f1 <= 1.0

    arms = [
        MultiBeirArmSummary(
            "scifact", "test", "BM25", 50, 10, 0.4, 0.5, 0.6, 0.48, 0.52, 2.0, 4.0
        ),
        MultiBeirArmSummary(
            "nfcorpus", "test", "BM25", 50, 10, 0.3, 0.4, 0.5, 0.35, 0.41, 2.0, 4.0
        ),
    ]
    ok = check_eval_regression_gate(arms, min_ndcg=0.40)
    assert ok.passed is True
    fail = check_eval_regression_gate(arms, min_ndcg=0.45)
    assert fail.passed is False
    assert any("nfcorpus" in v for v in fail.violations)


def test_api_incremental_ingest_and_research_summary(tmp_path: Path) -> None:
    allowed = tmp_path / "docs"
    allowed.mkdir()
    sample = allowed / "triton_note.md"
    sample.write_text(
        "# Triton Kernel Notes\n\nFused RMSNorm avoids extra HBM reads.",
        encoding="utf-8",
    )
    cfg = RagSettings(
        db_path=str(tmp_path / "rag.db"),
        allowed_ingest_root=str(allowed),
    )
    app = create_app(cfg)
    client = TestClient(app)

    res_ing = client.post("/api/ingest", json={"path": str(sample), "chunking": "markdown"})
    assert res_ing.status_code == 200
    body = res_ing.json()
    assert body["ingested_docs"] == 1
    assert body["incremental_chunks_added"] >= 1

    res_sum = client.get("/api/research/summary")
    assert res_sum.status_code == 200
    assert res_sum.json()["indexed_chunks"] >= 1
    assert res_sum.json()["judge_calibration"]


@pytest.mark.slow
def test_nli_deberta_calibration_slow() -> None:
    rep = evaluate_judge_calibration(backend="nli_deberta")
    assert rep.backend == "nli_deberta"
    assert rep.f1 >= 0.70


@pytest.mark.slow
def test_contrastive_and_nfcorpus_slow(tmp_path: Path) -> None:
    rep = finetune_bge_contrastive(
        output_dir=tmp_path / "bge_ft",
        max_train_triples=32,
        epochs=1,
        eval_corpus_limit=80,
        eval_query_limit=10,
    )
    assert rep.train_triples == 32
    arms = run_multi_beir_benchmark(
        datasets=("scifact", "nfcorpus"),
        corpus_limit=80,
        query_limit=10,
        use_neural=False,
    )
    assert len(arms) == 4
