# Changelog

All notable changes to **RAG Bench** are documented in this file based on tagged releases and git history.

## [Unreleased]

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
