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
ruff check --no-cache src tests
mypy --no-incremental --cache-dir=NUL src tests
pytest -m "not slow" -q
```

## Pull Request Guidelines

- Keep changes focused, strictly typed (`mypy --strict`), and backed by tests.
- Report real measured evaluation metrics only — never fabricate or cherry-pick subsets without full-corpus disclosure.
- For security vulnerabilities, **do not** open a public issue — follow [`SECURITY.md`](SECURITY.md).
- By submitting a pull request, you agree that your contribution will be licensed under the repository's [Apache License 2.0](LICENSE), with attribution preserved in git history.
