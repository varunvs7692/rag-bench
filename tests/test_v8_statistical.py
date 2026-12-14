"""Unit tests for v8 statistical testing, NLI sweep, negative-mode ablation, and LLM HyDE."""

from __future__ import annotations

import json
from typing import Any

import httpx

from rag_bench.beir_multi import paired_bootstrap_test
from rag_bench.contextual import generate_llm_hyde_passage
from rag_bench.contrastive_finetune import mine_bm25_hard_negatives
from rag_bench.judge import CalibrationCase, sweep_nli_calibration
from rag_bench.models import Document, EvalQuery


def test_paired_bootstrap_detects_significant_improvement() -> None:
    base = [0.40 + 0.01 * (i % 5) for i in range(40)]
    cand = [b + 0.12 for b in base]
    res = paired_bootstrap_test(base, cand, n_resamples=1000, seed=42)
    assert res.num_queries == 40
    assert res.mean_delta > 0.11
    assert res.ci_95_low > 0.0
    assert res.p_value < 0.01
    assert res.significant_p05 is True


def test_paired_bootstrap_identical_scores_not_significant() -> None:
    scores = [0.65, 0.72, 0.51, 0.88]
    res = paired_bootstrap_test(scores, scores, n_resamples=500, seed=7)
    assert res.mean_delta == 0.0
    assert res.p_value == 1.0
    assert res.significant_p05 is False


def test_negative_mining_modes_strictly_avoid_gold_and_test_leakage() -> None:
    docs = [
        Document(doc_id="d1", title="BM25 Lexical Search", content="BM25 inverse frequency"),
        Document(doc_id="d2", title="BM25 Stemming Note", content="BM25 term weights"),
        Document(doc_id="d3", title="Kubernetes Autoscaling", content="HPA pods CPU targets"),
    ]
    queries = [
        EvalQuery(query_id="q1", query="BM25 term weights", relevant_doc_ids=["d1"]),
    ]
    hard = mine_bm25_hard_negatives(
        queries, docs, exclude_query_ids={"q_test"}, max_triples=5, negative_mode="hard_bm25"
    )
    rand = mine_bm25_hard_negatives(
        queries, docs, exclude_query_ids={"q_test"}, max_triples=5, negative_mode="random_inbatch"
    )
    assert len(hard) == 1
    assert len(rand) == 1
    assert "BM25 inverse frequency" not in hard[0].hard_negative_text
    assert "BM25 inverse frequency" not in rand[0].hard_negative_text


def test_generate_llm_hyde_passage_retries_429_and_parses_content(monkeypatch: Any) -> None:
    calls = {"n": 0}

    class _FakeResp:
        def __init__(self, code: int, payload: dict[str, object]) -> None:
            self.status_code = code
            self._payload = payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError(
                    "err",
                    request=httpx.Request("POST", "https://example.test/chat/completions"),
                    response=httpx.Response(self.status_code),
                )

        def json(self) -> dict[str, object]:
            return self._payload

    class _FakeClient:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def post(self, _url: str, **_kwargs: object) -> _FakeResp:
            calls["n"] += 1
            if calls["n"] == 1:
                return _FakeResp(429, {})
            return _FakeResp(
                200,
                {
                    "choices": [
                        {"message": {"content": "Aspirin inhibits COX-1 platelet aggregation."}}
                    ]
                },
            )

    monkeypatch.setattr("rag_bench.contextual.httpx.Client", _FakeClient)
    monkeypatch.setattr("rag_bench.contextual.time.sleep", lambda _s: None)
    txt = generate_llm_hyde_passage("Aspirin inhibits COX-1", api_key="test-key")
    assert calls["n"] == 2
    assert "COX-1" in txt


def test_nli_calibration_sweep_splits_dev_and_heldout(monkeypatch: Any) -> None:
    def _fake_eval(
        backend: str = "lexical",
        cases: tuple[CalibrationCase, ...] = (),
        entailment_threshold: float = 0.45,
    ) -> object:
        from rag_bench.judge import JudgeCalibrationReport

        score = 0.99 if abs(entailment_threshold - 0.25) < 1e-6 else 0.70
        return JudgeCalibrationReport(
            backend=backend,
            num_cases=len(cases),
            accuracy=score,
            precision=score,
            recall=score,
            f1=score,
            cohen_kappa=round(score - 0.1, 4),
        )

    monkeypatch.setattr("rag_bench.judge.evaluate_judge_calibration", _fake_eval)
    rep = sweep_nli_calibration(thresholds=(0.15, 0.25, 0.45))
    assert rep.dev_cases == 8
    assert rep.heldout_cases == 8
    assert rep.selected_threshold == 0.25
    assert rep.heldout_f1 == 0.99
    assert json.loads(rep.model_dump_json())["selected_threshold"] == 0.25
