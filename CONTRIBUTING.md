# Contributing to RAG Bench

Thank you for contributing to RAG Bench!

## Local Setup

```bash
git clone https://github.com/varunvs7692/rag-bench.git
cd rag-bench
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Verification Checklist

```bash
PYTHONDONTWRITEBYTECODE=1 ruff check --no-cache src tests
mypy --no-incremental --cache-dir="/tmp/mypy_rag_bench" src tests && rm -rf /tmp/mypy_rag_bench
PYTHONDONTWRITEBYTECODE=1 pytest -m "not slow" -p no:cacheprovider -q
```

On Windows PowerShell:

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
ruff check --no-cache src tests
mypy --no-incremental --cache-dir="$env:TEMP\mypy_rag_bench" src tests
pytest -m "not slow" -p no:cacheprovider -q
Remove-Item -Recurse -Force -ErrorAction SilentlyContinue "$env:TEMP\mypy_rag_bench"
```

## Good First Issues

Looking for a well-scoped first PR? Pick one of these starter areas or open a [Good First Issue](.github/ISSUE_TEMPLATE/good_first_issue.yml):

1. **Additional BEIR dataset adapters** (`src/rag_bench/beir_multi.py`): add clean loaders and deterministic summary checks for extra BEIR corpora (e.g., `fiqa` or `arguana`).
2. **Router query archetype fixtures** (`src/rag_bench/router.py`, `tests/test_eval_diff_and_router.py`): expand edge-case unit tests for quoted identifiers, code paths, and multi-clause queries.
3. **Chunking boundary diagnostics** (`src/rag_bench/chunking.py`): add metadata counters and tests for code-fence preservation in Markdown chunking.
4. **Eval-gate report formatting** (`src/rag_bench/eval_diff.py`, `action.yml`): enrich per-arm delta summaries (MRR@10 alongside nDCG@10) in Markdown step outputs.

## Pull Request Guidelines

- Keep changes focused, strictly typed (`mypy --strict`), and backed by tests.
- Report real measured evaluation metrics only — never fabricate or cherry-pick subsets without full-corpus disclosure.
- For security vulnerabilities, **do not** open a public issue — follow [`SECURITY.md`](SECURITY.md).
- By submitting a pull request, you agree that your contribution will be licensed under the repository's [Apache License 2.0](LICENSE), with attribution preserved in git history.
