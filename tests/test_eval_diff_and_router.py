"""Tests for baseline eval-gate diffing, CLI flags, action.yml contract, and query router."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import rag_bench
from rag_bench.api import create_app
from rag_bench.beir_multi import MultiBeirArmSummary
from rag_bench.cli import app as cli_app
from rag_bench.eval_diff import compare_eval_baseline, parse_baseline_arms
from rag_bench.models import RagSettings, RetrievalStrategy
from rag_bench.router import QueryRouteDecision, route_query

ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def _make_arm(
    dataset: str,
    arm_name: str,
    ndcg: float,
    mrr: float = 0.5,
) -> MultiBeirArmSummary:
    return MultiBeirArmSummary(
        dataset=dataset,
        split="test",
        arm_name=arm_name,
        corpus_docs=400,
        num_queries=25,
        recall_at_1=0.4,
        recall_at_3=0.6,
        recall_at_10=0.75,
        mrr_at_10=mrr,
        ndcg_at_10=ndcg,
        p50_latency_ms=10.0,
        p95_latency_ms=20.0,
    )


def test_version_matches_pyproject() -> None:
    with (ROOT / "pyproject.toml").open("rb") as fh:
        pkg_ver = tomllib.load(fh)["project"]["version"]
    assert pkg_ver == "0.2.2"
    assert rag_bench.__version__ == pkg_ver


def test_compare_eval_baseline_pass_boundary_and_fail() -> None:
    arms = [
        _make_arm("scifact", "Contextual BM25", 0.585, mrr=0.52),
        _make_arm("nfcorpus", "Contextual Hybrid RRF", 0.520, mrr=0.48),
    ]
    baseline = [
        {
            "dataset": "scifact",
            "arm_name": "Contextual BM25",
            "ndcg_at_10": 0.600,
            "mrr_at_10": 0.50,
        },
        {
            "dataset": "nfcorpus",
            "arm_name": "Contextual Hybrid RRF",
            "ndcg_at_10": 0.500,
            "mrr_at_10": 0.45,
        },
    ]
    # Exact drop == 0.015 (IEEE-754: 0.585 - 0.600 = -0.015000000000000013) must pass.
    res = compare_eval_baseline(arms, baseline, max_drop=0.015)
    assert res.passed is True
    assert res.compared_arms == 2
    assert res.regressed_arms == []
    assert res.violations == []
    by_key = {(d.dataset, d.arm_name): d for d in res.deltas}
    assert by_key[("scifact", "Contextual BM25")].delta_ndcg10 == -0.015
    assert by_key[("scifact", "Contextual BM25")].delta_mrr == 0.02
    assert by_key[("nfcorpus", "Contextual Hybrid RRF")].delta_ndcg10 == 0.02
    assert by_key[("nfcorpus", "Contextual Hybrid RRF")].delta_mrr == 0.03

    regressed_arms = [
        _make_arm("scifact", "Contextual BM25", 0.5849, mrr=0.49),
        _make_arm("nfcorpus", "Contextual Hybrid RRF", 0.520, mrr=0.48),
    ]
    fail = compare_eval_baseline(regressed_arms, {"arms": baseline}, max_drop=0.015)
    assert fail.passed is False
    assert fail.regressed_arms == ["scifact:Contextual BM25"]
    assert len(fail.violations) == 1
    assert "delta -0.0151 < -0.0150" in fail.violations[0]

    # Also accepts research_summary.json {"beir_multi": [...]} wrapper.
    wrapped = compare_eval_baseline(arms, {"beir_multi": baseline}, max_drop=0.015)
    assert wrapped.passed is True


def test_compare_eval_baseline_missing_arms_and_empty() -> None:
    baseline = [
        {"dataset": "scifact", "arm_name": "BM25", "ndcg_at_10": 0.60, "mrr_at_10": 0.55},
        {"dataset": "scifact", "arm_name": "BGE Dense", "ndcg_at_10": 0.70, "mrr_at_10": 0.65},
    ]
    current = [
        _make_arm("scifact", "BM25", 0.60, mrr=0.55),
        _make_arm("scifact", "ColBERT", 0.68, mrr=0.60),
    ]

    non_strict = compare_eval_baseline(current, baseline, max_drop=0.015)
    assert non_strict.passed is True
    assert non_strict.compared_arms == 1
    assert non_strict.missing_current_arms == ["scifact:BGE Dense"]
    assert non_strict.new_arms == ["scifact:ColBERT"]

    strict = compare_eval_baseline(current, baseline, max_drop=0.015, strict_missing=True)
    assert strict.passed is False
    assert any("missing baseline arm" in v for v in strict.violations)

    disjoint = compare_eval_baseline([_make_arm("nfcorpus", "BM25", 0.55)], baseline)
    assert disjoint.passed is False
    assert disjoint.compared_arms == 0
    assert any("no matching" in v for v in disjoint.violations)

    empty = compare_eval_baseline([], baseline)
    assert empty.passed is False
    assert empty.compared_arms == 0


@pytest.mark.parametrize("bad_num", [float("nan"), float("inf"), float("-inf"), True, "0.5"])
def test_compare_eval_baseline_rejects_non_finite_and_invalid_values(bad_num: Any) -> None:
    good_arm = [_make_arm("scifact", "BM25", 0.60)]
    good_base = [{"dataset": "scifact", "arm_name": "BM25", "ndcg_at_10": 0.60, "mrr_at_10": 0.5}]

    with pytest.raises(ValueError):
        compare_eval_baseline(good_arm, good_base, max_drop=bad_num)

    with pytest.raises(ValueError):
        compare_eval_baseline(
            good_arm,
            [{"dataset": "scifact", "arm_name": "BM25", "ndcg_at_10": bad_num}],
        )

    with pytest.raises(ValueError):
        compare_eval_baseline(
            good_arm,
            [
                {
                    "dataset": "scifact",
                    "arm_name": "BM25",
                    "ndcg_at_10": 0.60,
                    "mrr_at_10": bad_num,
                }
            ],
        )

    if isinstance(bad_num, float):
        with pytest.raises(ValueError):
            compare_eval_baseline([_make_arm("scifact", "BM25", bad_num)], good_base)
        with pytest.raises(ValueError):
            compare_eval_baseline([_make_arm("scifact", "BM25", 0.60, mrr=bad_num)], good_base)


def test_compare_eval_baseline_rejects_malformed_structures_and_overflow() -> None:
    with pytest.raises(ValueError):
        parse_baseline_arms("not-a-list")
    with pytest.raises(ValueError):
        parse_baseline_arms({"wrong_key": []})
    with pytest.raises(ValueError):
        parse_baseline_arms([{"dataset": "scifact", "arm_name": "BM25"}])
    with pytest.raises(ValueError):
        parse_baseline_arms(["not-a-dict"])
    with pytest.raises(ValueError):
        parse_baseline_arms([{"dataset": " ", "arm_name": "BM25", "ndcg_at_10": 0.6}])
    with pytest.raises(ValueError):
        parse_baseline_arms(
            [
                {"dataset": "scifact", "arm_name": "BM25", "ndcg_at_10": 0.6},
                {"dataset": "scifact", "arm_name": "BM25", "ndcg_at_10": 0.61},
            ]
        )
    with pytest.raises(ValueError):
        compare_eval_baseline(
            [_make_arm("scifact", "BM25", 0.6)],
            [{"dataset": "scifact", "arm_name": "BM25", "ndcg_at_10": 0.6}],
            max_drop=-0.01,
        )
    with pytest.raises(ValueError):
        compare_eval_baseline(
            [_make_arm("scifact", "BM25", 1e308)],
            [{"dataset": "scifact", "arm_name": "BM25", "ndcg_at_10": -1e308}],
        )
    with pytest.raises(ValueError):
        compare_eval_baseline(
            [_make_arm("scifact", "BM25", 0.6), _make_arm("scifact", "BM25", 0.62)],
            [{"dataset": "scifact", "arm_name": "BM25", "ndcg_at_10": 0.6}],
        )
    # Explicit null mrr_at_10 must be rejected (not coerced to 0.0).
    with pytest.raises(ValueError):
        parse_baseline_arms(
            [{"dataset": "scifact", "arm_name": "BM25", "ndcg_at_10": 0.6, "mrr_at_10": None}]
        )
    # Malformed 'arms' key must raise instead of falling through to 'beir_multi'.
    with pytest.raises(ValueError):
        parse_baseline_arms(
            {
                "arms": "corrupt",
                "beir_multi": [{"dataset": "scifact", "arm_name": "BM25", "ndcg_at_10": 0.6}],
            }
        )
    # JSON overflow literal (1e309 -> inf) must be rejected.
    with pytest.raises(ValueError):
        parse_baseline_arms(
            json.loads('[{"dataset": "scifact", "arm_name": "BM25", "ndcg_at_10": 1e309}]')
        )
    # -0.0 threshold normalizes to +0.0.
    neg_zero = compare_eval_baseline(
        [_make_arm("scifact", "BM25", 0.6)],
        [{"dataset": "scifact", "arm_name": "BM25", "ndcg_at_10": 0.6}],
        max_drop=-0.0,
    )
    assert neg_zero.passed is True
    assert math.copysign(1.0, neg_zero.max_drop_threshold) > 0
    # Sub-1e-4 regression prints unambiguous higher-precision delta.
    tiny_drop = compare_eval_baseline(
        [_make_arm("scifact", "BM25", 0.5849999)],
        [{"dataset": "scifact", "arm_name": "BM25", "ndcg_at_10": 0.600}],
        max_drop=0.015,
    )
    assert tiny_drop.passed is False
    assert "delta -0.0150001" in tiny_drop.violations[0]


def test_cli_eval_gate_baseline_output_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_arms = [
        _make_arm("scifact", "Contextual BM25", 0.60, mrr=0.52),
        _make_arm("nfcorpus", "Contextual BM25", 0.52, mrr=0.45),
    ]
    calls = 0

    def _fake_run(**_kwargs: object) -> list[MultiBeirArmSummary]:
        nonlocal calls
        calls += 1
        return fake_arms

    monkeypatch.setattr("rag_bench.beir_multi.run_multi_beir_benchmark", _fake_run)

    # Without --baseline: exact existing schema (no baseline_diff key).
    res_plain = runner.invoke(cli_app, ["eval-gate", "--min-ndcg", "0.50"])
    assert res_plain.exit_code == 0
    plain_data = json.loads(res_plain.stdout)
    assert set(plain_data.keys()) == {
        "passed",
        "min_ndcg_threshold",
        "checked_datasets",
        "violations",
    }
    assert plain_data["passed"] is True

    # With --baseline passing and --output writing LF UTF-8.
    base_ok = tmp_path / "baseline_ok.json"
    base_ok.write_text(
        json.dumps(
            [
                {"dataset": "scifact", "arm_name": "Contextual BM25", "ndcg_at_10": 0.61},
                {"dataset": "nfcorpus", "arm_name": "Contextual BM25", "ndcg_at_10": 0.51},
            ]
        ),
        encoding="utf-8",
    )
    out_file = tmp_path / "sub" / "gate.json"
    res_ok = runner.invoke(
        cli_app,
        [
            "eval-gate",
            "--min-ndcg",
            "0.50",
            "--baseline",
            str(base_ok),
            "--max-drop",
            "0.015",
            "--output",
            str(out_file),
        ],
    )
    assert res_ok.exit_code == 0
    raw_bytes = out_file.read_bytes()
    assert b"\r\n" not in raw_bytes
    assert raw_bytes.endswith(b"\n")
    ok_data = json.loads(raw_bytes.decode("utf-8"))
    assert ok_data["passed"] is True
    assert ok_data["baseline_diff"]["compared_arms"] == 2
    assert ok_data["baseline_diff"]["regressed_arms"] == []

    # Regression fails with exit code 1 even when above min_ndcg floor.
    base_hi = tmp_path / "baseline_hi.json"
    base_hi.write_text(
        json.dumps(
            [{"dataset": "scifact", "arm_name": "Contextual BM25", "ndcg_at_10": 0.65}]
        ),
        encoding="utf-8",
    )
    res_fail = runner.invoke(
        cli_app,
        ["eval-gate", "--min-ndcg", "0.50", "--baseline", str(base_hi), "--max-drop", "0.015"],
    )
    assert res_fail.exit_code == 1
    fail_data = json.loads(res_fail.stdout)
    assert fail_data["passed"] is False
    assert fail_data["baseline_diff"]["regressed_arms"] == ["scifact:Contextual BM25"]
    assert fail_data["violations"]

    # Error paths fail fast (exit code 2) before calling benchmark.
    calls_before_errors = calls
    out_dir = tmp_path / "existing_dir"
    out_dir.mkdir()
    assert runner.invoke(cli_app, ["eval-gate", "--output", str(out_dir)]).exit_code == 2

    parent_file = tmp_path / "not_a_dir"
    parent_file.write_text("x", encoding="utf-8")
    # Passing a file as output parent triggers OSError when writing.
    assert (
        runner.invoke(cli_app, ["eval-gate", "--output", str(parent_file / "gate.json")]).exit_code
        == 2
    )
    assert calls == calls_before_errors + 1  # --output parent OSError triggers on write

    calls_before_bad_inputs = calls
    missing_base = str(tmp_path / "missing.json")
    assert runner.invoke(cli_app, ["eval-gate", "--baseline", missing_base]).exit_code == 2
    assert runner.invoke(cli_app, ["eval-gate", "--baseline", str(out_dir)]).exit_code == 2
    bad_nan = tmp_path / "bad_nan.json"
    bad_nan.write_text(
        '[{"dataset": "scifact", "arm_name": "BM25", "ndcg_at_10": NaN}]',
        encoding="utf-8",
    )
    assert runner.invoke(cli_app, ["eval-gate", "--baseline", str(bad_nan)]).exit_code == 2
    assert runner.invoke(cli_app, ["eval-gate", "--max-drop", "-0.1"]).exit_code == 2
    assert runner.invoke(cli_app, ["eval-gate", "--max-drop", "nan"]).exit_code == 2
    assert runner.invoke(cli_app, ["eval-gate", "--min-ndcg", "inf"]).exit_code == 2
    assert calls == calls_before_bad_inputs

    # Non-finite arm metric returned at runtime fails cleanly with exit code 2.
    monkeypatch.setattr(
        "rag_bench.beir_multi.run_multi_beir_benchmark",
        lambda **_kw: [_make_arm("scifact", "Contextual BM25", float("nan"))],
    )
    res_nan_arm = runner.invoke(cli_app, ["eval-gate", "--baseline", str(base_ok)])
    assert res_nan_arm.exit_code == 2
    assert "--baseline" not in res_nan_arm.output


def test_committed_golden_baseline_fixture_and_cli_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline_path = ROOT / "results" / "eval_gate_baseline.json"
    assert baseline_path.is_file()
    payload = json.loads(baseline_path.read_text(encoding="utf-8"))
    parsed = parse_baseline_arms(payload)

    expected_keys = {
        ("scifact", "Contextual BM25"),
        ("scifact", "Contextual Hybrid RRF"),
        ("nfcorpus", "Contextual BM25"),
        ("nfcorpus", "Contextual Hybrid RRF"),
    }
    assert set(parsed.keys()) == expected_keys
    for metrics in parsed.values():
        assert math.isfinite(metrics.ndcg_at_10) and metrics.ndcg_at_10 >= 0.0
        assert math.isfinite(metrics.mrr_at_10) and metrics.mrr_at_10 >= 0.0

    matching_arms = [
        _make_arm(ds, arm, m.ndcg_at_10, mrr=m.mrr_at_10) for (ds, arm), m in parsed.items()
    ]
    diff_ok = compare_eval_baseline(matching_arms, payload, max_drop=0.015, strict_missing=True)
    assert diff_ok.passed is True
    assert diff_ok.compared_arms == 4
    assert diff_ok.regressed_arms == []

    monkeypatch.setattr(
        "rag_bench.beir_multi.run_multi_beir_benchmark",
        lambda **_kw: matching_arms,
    )
    cli_ok = runner.invoke(
        cli_app,
        [
            "eval-gate",
            "--min-ndcg",
            "0.40",
            "--baseline",
            str(baseline_path),
            "--max-drop",
            "0.015",
        ],
    )
    assert cli_ok.exit_code == 0
    ok_json = json.loads(cli_ok.stdout)
    assert ok_json["passed"] is True
    assert ok_json["baseline_diff"]["compared_arms"] == 4
    assert ok_json["baseline_diff"]["regressed_arms"] == []

    # Drop one arm's nDCG@10 by > max_drop (0.02 > 0.015) and verify exit code 1.
    regressed_arms = [
        _make_arm(
            ds,
            arm,
            round(m.ndcg_at_10 - (0.02 if (ds, arm) == ("scifact", "Contextual BM25") else 0.0), 4),
            mrr=m.mrr_at_10,
        )
        for (ds, arm), m in parsed.items()
    ]
    monkeypatch.setattr(
        "rag_bench.beir_multi.run_multi_beir_benchmark",
        lambda **_kw: regressed_arms,
    )
    cli_fail = runner.invoke(
        cli_app,
        [
            "eval-gate",
            "--min-ndcg",
            "0.40",
            "--baseline",
            str(baseline_path),
            "--max-drop",
            "0.015",
        ],
    )
    assert cli_fail.exit_code == 1
    fail_json = json.loads(cli_fail.stdout)
    assert fail_json["passed"] is False
    assert fail_json["baseline_diff"]["regressed_arms"] == ["scifact:Contextual BM25"]
    assert fail_json["violations"]


def test_action_yml_baseline_inputs_and_summary(tmp_path: Path) -> None:
    text = (ROOT / "action.yml").read_text(encoding="utf-8")
    for token in (
        "baseline-path:",
        "max-drop:",
        "BASELINE_PATH:",
        "MAX_DROP:",
        'rm -f "${RUNNER_TEMP}/rag_gate.json"',
        '--baseline="${BASELINE_PATH}"',
        'if [ -n "${MAX_DROP}" ]',
        "--max-drop",
        "--output",
    ):
        assert token in text

    marker_start = text.index("python - <<'PY'\n") + len("python - <<'PY'\n")
    marker_end = text.index("\n        PY", marker_start)
    script = textwrap.dedent(text[marker_start:marker_end])

    payload = {
        "passed": False,
        "min_ndcg_threshold": 0.5,
        "checked_datasets": {"scifact": 0.60},
        "violations": ["scifact/BM25: nDCG@10 0.6000 vs baseline 0.6500 (delta -0.0500 < -0.0150)"],
        "baseline_diff": {
            "compared_arms": 1,
            "max_drop_threshold": 0.015,
            "regressed_arms": ["scifact:BM25"],
        },
    }
    (tmp_path / "rag_gate.json").write_text(json.dumps(payload), encoding="utf-8")
    gh_out = tmp_path / "out.txt"
    gh_sum = tmp_path / "sum.md"
    gh_out.write_text("", encoding="utf-8")
    gh_sum.write_text("", encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-c", script],
        env={
            **os.environ,
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_OUTPUT": str(gh_out),
            "GITHUB_STEP_SUMMARY": str(gh_sum),
            "MIN_NDCG": "0.50",
            "MAX_DROP": "0.015",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "passed=false" in gh_out.read_text(encoding="utf-8")
    summary = gh_sum.read_text(encoding="utf-8")
    assert "Baseline diff:" in summary
    assert "regressed `1`" in summary


def test_router_archetypes_determinism_and_confidence() -> None:
    exact_short = route_query("ERR_CONNECTION_REFUSED jsonb_path_ops")
    assert exact_short.strategy == RetrievalStrategy.BM25
    assert exact_short.archetype == "exact_identifier"
    assert exact_short.use_crag is False
    assert math.isfinite(exact_short.confidence) and 0.0 <= exact_short.confidence <= 1.0
    assert exact_short.reason

    exact_nl = route_query(
        "Where should I configure max.poll.interval.ms when consumers stall during deploys?"
    )
    assert exact_nl.strategy == RetrievalStrategy.HYBRID_RRF
    assert exact_nl.archetype == "exact_identifier"

    multi_vs = route_query("OAuth vs mTLS")
    assert multi_vs.strategy == RetrievalStrategy.GRAPH_HYBRID_RRF
    assert multi_vs.archetype == "multi_clause"
    assert multi_vs.use_crag is False

    multi_crag = route_query(
        "How do Postgres partial indexes scale under write skew and "
        "how does Redis Lua rate limiting handle burst traffic?"
    )
    assert multi_crag.strategy == RetrievalStrategy.GRAPH_HYBRID_RRF
    assert multi_crag.archetype == "multi_clause"
    assert multi_crag.use_crag is True

    multi_semi = route_query("Explain Kafka consumer rebalancing; tune autovacuum thresholds")
    assert multi_semi.strategy == RetrievalStrategy.GRAPH_HYBRID_RRF
    assert multi_semi.use_crag is True

    conceptual_deep = route_query(
        "Why does late interaction retrieval preserve fine-grained token alignment?"
    )
    assert conceptual_deep.strategy == RetrievalStrategy.COLBERT_MAXSIM
    assert conceptual_deep.archetype == "conceptual"

    conceptual_and = route_query(
        "Explain architecture and intuition behind late interaction retrieval"
    )
    assert conceptual_and.strategy == RetrievalStrategy.COLBERT_MAXSIM
    assert conceptual_and.archetype == "conceptual"

    compare_and = route_query("Compare OAuth and mTLS")
    assert compare_and.strategy == RetrievalStrategy.GRAPH_HYBRID_RRF
    assert compare_and.archetype == "multi_clause"

    exact_and = route_query("ERR_CONNECTION_REFUSED and timeouts")
    assert exact_and.strategy == RetrievalStrategy.BM25
    assert exact_and.archetype == "exact_identifier"

    conceptual_applied = route_query("How do I index a skewed Postgres jobs table?")
    assert conceptual_applied.strategy == RetrievalStrategy.HYBRID_RRF_RERANK
    assert conceptual_applied.archetype == "conceptual"

    empty = route_query("   ")
    assert empty.strategy == RetrievalStrategy.HYBRID_RRF_RERANK
    assert empty.archetype == "general"
    assert math.isfinite(empty.confidence)
    assert empty.reason

    # Quoted literals containing clause delimiters must stay exact-identifier (no false CRAG).
    quoted_semi = route_query('What is "foo; bar"?')
    assert quoted_semi.strategy == RetrievalStrategy.BM25
    assert quoted_semi.archetype == "exact_identifier"
    assert quoted_semi.use_crag is False

    quoted_vs = route_query('Explain "alpha vs beta"')
    assert quoted_vs.strategy == RetrievalStrategy.BM25
    assert quoted_vs.archetype == "exact_identifier"
    assert quoted_vs.use_crag is False

    # Separators outside quotes still trigger multi-clause routing.
    quoted_compare = route_query('Compare "alpha" and "beta"')
    assert quoted_compare.strategy == RetrievalStrategy.GRAPH_HYBRID_RRF
    assert quoted_compare.archetype == "multi_clause"

    # Punctuation-only / trailing semicolon must not falsely route to GraphRAG + CRAG.
    for delim_only in ("   ;   ", "foo;"):
        d = route_query(delim_only)
        assert d.archetype == "general"
        assert d.strategy == RetrievalStrategy.HYBRID_RRF_RERANK
        assert d.use_crag is False

    # lowerCamelCase identifiers route as exact identifiers; long NL + single backticked token
    # stays HYBRID_RRF instead of dropping dense vectors.
    camel = route_query("getUserById returns null")
    assert camel.archetype == "exact_identifier"
    assert camel.strategy == RetrievalStrategy.BM25

    backtick_nl = route_query(
        "Where should I configure `max.poll.interval.ms` when consumers stall during deploys?"
    )
    assert backtick_nl.archetype == "exact_identifier"
    assert backtick_nl.strategy == RetrievalStrategy.HYBRID_RRF

    quoted_phrase_long = route_query(
        'What does the exact error "connection reset by peer" mean in production deployments?'
    )
    assert quoted_phrase_long.archetype == "exact_identifier"
    assert quoted_phrase_long.strategy == RetrievalStrategy.BM25

    # Determinism check.
    assert route_query("ERR_CONNECTION_REFUSED jsonb_path_ops") == exact_short
    assert route_query("OAuth vs mTLS") == multi_vs


def test_api_route_endpoint_and_auto_route_backwards_compat(tmp_path: Path) -> None:
    app = create_app(RagSettings(db_path=str(tmp_path / "router.db")))
    client = TestClient(app)

    r_route = client.post("/api/route", json={"query": "ERR_CONNECTION_REFUSED"})
    assert r_route.status_code == 200
    decision = QueryRouteDecision.model_validate(r_route.json())
    assert decision.strategy == RetrievalStrategy.BM25
    assert decision.archetype == "exact_identifier"

    # PII is redacted before echoing query from /api/route without triggering false exact match.
    r_pii = client.post("/api/route", json={"query": "Why did alice@corp.io trigger timeouts?"})
    assert r_pii.status_code == 200
    assert "alice@corp.io" not in r_pii.json()["query"]
    assert "[REDACTED_EMAIL]" in r_pii.json()["query"]
    assert r_pii.json()["archetype"] == "conceptual"
    assert r_pii.json()["strategy"] == "colbert_maxsim"

    # Default auto_route=False preserves caller-supplied strategy verbatim.
    r_default = client.post(
        "/api/query",
        json={
            "query": "Why does Reciprocal Rank Fusion combine lexical and dense scores?",
            "strategy": "bm25",
            "use_cache": False,
        },
    )
    assert r_default.status_code == 200
    assert r_default.json()["strategy"] == "bm25"

    # Opt-in auto_route=True uses route_query decision.
    r_auto = client.post(
        "/api/query",
        json={
            "query": "Why does Reciprocal Rank Fusion combine lexical and dense scores?",
            "strategy": "bm25",
            "auto_route": True,
            "use_cache": False,
        },
    )
    assert r_auto.status_code == 200
    assert r_auto.json()["strategy"] == "colbert_maxsim"

    # Streaming endpoint honors auto_route=True without breaking auto_route=False.
    with client.stream(
        "POST",
        "/api/query/stream",
        json={
            "query": "Compare OAuth vs mTLS",
            "strategy": "bm25",
            "auto_route": True,
            "use_cache": False,
        },
    ) as stream_resp:
        assert stream_resp.status_code == 200
        body = "".join(stream_resp.iter_text())
        assert '"strategy": "graph_hybrid_rrf"' in body

    # Auth enforcement applies automatically to /api/route.
    auth_app = create_app(RagSettings(db_path=str(tmp_path / "auth.db"), api_key="top-secret"))
    auth_client = TestClient(auth_app)
    assert auth_client.post("/api/route", json={"query": "OAuth vs mTLS"}).status_code == 401
    assert (
        auth_client.post(
            "/api/route",
            headers={"Authorization": "Bearer top-secret"},
            json={"query": "OAuth vs mTLS"},
        ).status_code
        == 200
    )
