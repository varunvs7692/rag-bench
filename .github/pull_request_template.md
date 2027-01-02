## Summary
-

## Verification
- [ ] `ruff check --no-cache src tests`
- [ ] `mypy --no-incremental --cache-dir="$TMPDIR/mypy_rag_bench" src tests` (or `$env:TEMP\mypy_rag_bench` on PowerShell)
- [ ] `pytest -m "not slow" -p no:cacheprovider -q`

## Checklist
- [ ] Non-breaking or explicitly documented
- [ ] No secrets or fabricated benchmark metrics
- [ ] Tests added/updated for behavioral changes
