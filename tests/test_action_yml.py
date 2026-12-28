"""Tests validating the composite GitHub Action Eval Gate (action.yml)."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _extract_embedded_script() -> str:
    text = (ROOT / "action.yml").read_text(encoding="utf-8")
    marker_start = text.index("python - <<'PY'\n") + len("python - <<'PY'\n")
    marker_end = text.index("\n        PY", marker_start)
    return textwrap.dedent(text[marker_start:marker_end])


def _run_embedded(
    tmp_path: Path,
    payload: dict[str, object],
    min_ndcg: str = "0.50",
) -> tuple[subprocess.CompletedProcess[str], dict[str, str], str]:
    (tmp_path / "rag_gate.json").write_text(json.dumps(payload), encoding="utf-8")
    gh_out = tmp_path / "github_output.txt"
    gh_sum = tmp_path / "github_summary.md"
    gh_out.write_text("", encoding="utf-8")
    gh_sum.write_text("", encoding="utf-8")

    env = {
        **os.environ,
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(gh_out),
        "GITHUB_STEP_SUMMARY": str(gh_sum),
        "MIN_NDCG": min_ndcg,
    }
    proc = subprocess.run(
        [sys.executable, "-c", _extract_embedded_script()],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    outputs = dict(
        line.split("=", 1)
        for line in gh_out.read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    summary = gh_sum.read_text(encoding="utf-8")
    return proc, outputs, summary


def test_action_yml_structure_and_node24() -> None:
    action_path = ROOT / "action.yml"
    assert action_path.exists()
    text = action_path.read_text(encoding="utf-8")

    assert "using: 'composite'" in text
    assert "actions/setup-python@v7" in text
    assert "ragbench eval-gate" in text
    for required in (
        "min-ndcg:",
        "corpus-limit:",
        "query-limit:",
        "passed:",
        "min-dataset-ndcg:",
        "violations:",
        "checked_datasets",
    ):
        assert required in text

    ast.parse(_extract_embedded_script())


def test_action_yml_embedded_pass_branch(tmp_path: Path) -> None:
    payload = {
        "passed": True,
        "min_ndcg_threshold": 0.5,
        "checked_datasets": {"scifact": 0.8625, "nfcorpus": 0.5134},
        "violations": [],
    }
    proc, outputs, summary = _run_embedded(tmp_path, payload)
    assert proc.returncode == 0
    assert outputs["passed"] == "true"
    assert outputs["min_dataset_ndcg"] == "0.5134"
    assert outputs["violations"] == ""
    assert "**PASS**" in summary


def test_action_yml_embedded_fail_and_sanitizes_newlines(tmp_path: Path) -> None:
    payload = {
        "passed": False,
        "min_ndcg_threshold": 0.70,
        "checked_datasets": {"nfcorpus": 0.5134},
        "violations": ["nfcorpus\npassed=true"],
    }
    proc, outputs, summary = _run_embedded(tmp_path, payload, min_ndcg="0.70")
    assert proc.returncode == 0
    assert outputs["passed"] == "false"
    assert outputs["min_dataset_ndcg"] == "0.5134"
    assert outputs["violations"] == "nfcorpus passed=true"
    assert "**FAIL**" in summary
    assert "- nfcorpus passed=true" in summary


def test_action_yml_embedded_empty_datasets(tmp_path: Path) -> None:
    payload = {
        "passed": False,
        "min_ndcg_threshold": 0.50,
        "checked_datasets": {},
        "violations": ["no datasets"],
    }
    proc, outputs, _ = _run_embedded(tmp_path, payload)
    assert proc.returncode == 0
    assert outputs["passed"] == "false"
    assert outputs["min_dataset_ndcg"] == "0.0"
