# Security Policy

## Supported Versions

Only the latest minor release line receives security fixes.

| Version | Supported |
| ------- | --------- |
| `0.2.x` | Yes |
| `0.1.x` | No (upgrade to `0.2.x`) |

## Reporting a Vulnerability

Please **do not** open public GitHub issues for security vulnerabilities.

Instead, report vulnerabilities privately through one of these channels:

1. **GitHub Security Advisories (preferred):**
   <https://github.com/varunvs7692/rag-bench/security/advisories/new>
2. **Email:** `varunvs7692@gmail.com`

Include as much detail as possible:

- Affected version, commit SHA, or CLI/API endpoint
- Clear reproduction steps or proof-of-concept input
- Expected vs. actual security boundary behavior
- Potential impact (e.g., path escape, auth bypass, PII/secret leakage, upload abuse, DoS)

We aim to acknowledge reports on a best-effort basis within **5 business days** and coordinate a fix before public disclosure.

## Security Model & Boundaries

`rag-bench` provides layered controls for local evaluation, CLI gating, and optional FastAPI serving:

- **API Authentication & Rate Limiting:** Configure `RAG_API_KEY` (Bearer token or `X-API-Key`) and `RAG_RATE_LIMIT_RPM` via `RagSettings` (`RagSecurityMiddleware`) whenever serving beyond localhost. Explicit `RAG_CORS_ORIGINS` are required for credentialed cross-origin requests; wildcard origins disable `allow_credentials`.
- **PII & Secret Redaction:** `redact_pii` (`RAG_REDACT_PII_ENABLED=true` by default) masks common email, API token, JWT, SSN, and phone patterns on `/api/query`, `/api/query/stream`, `/api/crag`, and `/api/route` before downstream retrieval, logging, or optional external LLM calls. Regex redaction is defense-in-depth and does not guarantee detection of all sensitive strings.
- **Ingestion Confinement & Upload Controls:** `/api/ingest` resolves paths strictly within `RAG_ALLOWED_INGEST_ROOT` / `RAG_INGEST_ROOT`, blocks traversal, NUL bytes, symlink escapes, and sensitive path segments/patterns (`.env`, `.git/`, `.ssh`, `.aws`, `.gnupg`, `.pem`, `.key`, `id_rsa`, `id_ed25519`, `credentials`). `/api/ingest/upload` enforces filename sanitization, extension allowlisting, and `RAG_MAX_UPLOAD_BYTES` (default 10 MiB).
- **External Backends & Models:** When `RAG_PROVIDER=openai`, `RAG_EMBEDDER_BACKEND=bge`, `RAG_REDIS_URL`, or `RAG_PGVECTOR_DSN` are configured, treat credentials and network boundaries according to your deployment environment. Default CLI routing (`route_query`) and `eval-gate` diffing (`compare_eval_baseline`) are offline and zero-network after dataset fetch.

## Out of Scope

- Deployments exposing the FastAPI server without `RAG_API_KEY` or behind permissive network rules.
- Expected heuristic limitations in regex-based PII redaction, lexical faithfulness scoring, or query routing.
- Vulnerabilities in third-party upstream datasets or pretrained model weights hosted outside this repository.
