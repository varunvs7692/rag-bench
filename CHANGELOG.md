# Changelog

All notable changes to **RAG Bench** are documented in this file based on tagged releases and git history.

## [Unreleased]

### Added
- Committed unit and CLI regression tests against the golden baseline fixture `results/eval_gate_baseline.json` in `tests/test_eval_diff_and_router.py`.
- Added `.github/ISSUE_TEMPLATE/good_first_issue.yml`, `.github/CODEOWNERS`, and a curated Good First Issues list in `CONTRIBUTING.md`.

### Changed
- Modularized oversized modules (`api.py` -> `api_schemas.py`, `judge.py` -> `judge_calibration.py`, `retrieval.py` -> `lexical_rerank.py`) to `<= 350` lines per file while preserving 100% backward-compatible re-exports and monkeypatch seams.
- Replaced Windows-incompatible `--cache-dir=NUL` mypy examples in `CONTRIBUTING.md` and `.github/pull_request_template.md` with cross-platform cache-free commands.

## [0.2.2] - 2027-01-02

### Added
- Committed deterministic non-neural BeIR baseline (`results/eval_gate_baseline.json`, 4 arms across SciFact and NFCorpus) and wired `baseline-path` + `max-drop: 0.015` into CI `dogfood-action`.

### Changed
- Upgraded CI typecheck from `mypy src` to strict `mypy src tests`.
- Split `retrieval.py` into `embedder.py`, `neural_rerank.py`, and `retrieval.py`, and split `contrastive_finetune.py` into `contrastive_mining.py` and `contrastive_finetune.py` with full backwards-compatible re-exports.

## [0.2.1] - 2027-01-01

### Changed
- Upgraded license from MIT to **Apache License, Version 2.0** (added `NOTICE`, `CITATION.cff`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, and issue/PR templates). Prior releases (`<= v0.2.0`) remain MIT-licensed.
- Aligned BibTeX year (`2026--2027`) and added package metadata (`authors`, `keywords`, `classifiers`, `[project.urls]`) to `pyproject.toml`.
- Added subtle upstream attribution link footer to `action.yml` summaries and README BibTeX / badge snippets.

### Security
- Fixed CodeQL `py/path-injection` in `src/rag_bench/api.py` (`_confine_ingest_path`) using canonical `os.path.realpath` + prefix boundary checks.
- Fixed CodeQL `py/polynomial-redos` in `src/rag_bench/router.py` and `src/rag_bench/crag.py` by replacing regex clause splitting with a linear-time `O(n)` token splitter (`split_query_clauses`).
- Added `.github/dependabot.yml` and `.github/workflows/codeql.yml` (Python; `0` open alerts).

## [0.2.0] - 2026-12-30

### Added
- Eval-gate baseline diffing (`eval_diff.py`, `--baseline`, `--max-drop`, `--output`).
- Deterministic zero-network query router (`router.py`, `POST /api/route`, optional `auto_route=true`).
- `SECURITY.md` vulnerability reporting policy and `.github/workflows/release.yml` OIDC workflow.
