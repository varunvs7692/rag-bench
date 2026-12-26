"""PII redaction guardrail, Bearer Auth, Rate Limiting, and Prometheus /metrics for RAG Bench."""

from __future__ import annotations

import hmac
import re
import threading
import time
from collections import defaultdict, deque

from fastapi import Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    (
        "API_SECRET",
        re.compile(
            r"\b(?:"
            r"sk-[A-Za-z0-9_-]{16,}"
            r"|ghp_[A-Za-z0-9]{16,}"
            r"|github_pat_[A-Za-z0-9_]{20,}"
            r"|hf_[A-Za-z0-9]{16,}"
            r"|AKIA[0-9A-Z]{16}"
            r"|AIza[0-9A-Za-z_-]{30,}"
            r")\b"
        ),
    ),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")),
)

_KNOWN_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"})
_MAX_TRACKED_CLIENTS = 1024


def _escape_prom_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Mask emails, API tokens, JWTs, SSNs, and phones before external LLM inference."""
    found: list[str] = []
    cleaned = text
    for label, pattern in _PII_PATTERNS:
        if pattern.search(cleaned):
            found.append(label)
            cleaned = pattern.sub(f"[REDACTED_{label}]", cleaned)
    return cleaned, found


class RagPrometheusRegistry:
    """Thread-safe Prometheus telemetry counters for rag-bench."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests: dict[tuple[str, str, int], int] = defaultdict(int)
        self.duration_sum = 0.0
        self.duration_count = 0
        self.pii_redactions_total = 0
        self.auth_rejections = 0
        self.rate_limited = 0

    def observe(self, method: str, path: str, status: int, sec: float) -> None:
        safe_method = method.upper() if method.upper() in _KNOWN_METHODS else "OTHER"
        safe_path = _escape_prom_label(path)
        with self._lock:
            self.requests[(safe_method, safe_path, status)] += 1
            self.duration_sum += sec
            self.duration_count += 1

    def inc_auth_rejection(self) -> None:
        with self._lock:
            self.auth_rejections += 1

    def inc_rate_limited(self) -> None:
        with self._lock:
            self.rate_limited += 1

    def inc_pii_redactions(self, count: int = 1) -> None:
        with self._lock:
            self.pii_redactions_total += count

    def render(self) -> str:
        lines = [
            "# HELP http_requests_total Total HTTP requests handled by rag-bench",
            "# TYPE http_requests_total counter",
        ]
        with self._lock:
            for (method, path, status), cnt in sorted(self.requests.items()):
                lines.append(
                    f'http_requests_total{{service="rag-bench",method="{method}",'
                    f'path="{path}",status="{status}"}} {cnt}'
                )
            lines.extend(
                [
                    'http_request_duration_seconds_sum{service="rag-bench"} '
                    f"{self.duration_sum:.6f}",
                    'http_request_duration_seconds_count{service="rag-bench"} '
                    f"{self.duration_count}",
                    f'pii_redactions_total{{service="rag-bench"}} {self.pii_redactions_total}',
                    f'security_auth_rejections_total{{service="rag-bench"}} {self.auth_rejections}',
                    f'security_rate_limited_total{{service="rag-bench"}} {self.rate_limited}',
                ]
            )
        return "\n".join(lines) + "\n"


class RagSecurityMiddleware(BaseHTTPMiddleware):
    """Bearer Auth, sliding-window RPM rate limiter, and Prometheus /metrics endpoint."""

    def __init__(
        self,
        app: object,
        registry: RagPrometheusRegistry,
        api_key: str | None = None,
        rate_limit_rpm: int = 240,
    ) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self.registry = registry
        self.api_key = api_key
        self.rate_limit_rpm = rate_limit_rpm
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _prune_stale_clients(self, now: float) -> None:
        stale_keys: list[str] = []
        for client_key, q in self._hits.items():
            while q and now - q[0] >= 60.0:
                q.popleft()
            if not q:
                stale_keys.append(client_key)
        for client_key in stale_keys:
            del self._hits[client_key]

    def _authorized(self, request: Request) -> bool:
        if not self.api_key:
            return True
        auth = request.headers.get("authorization", "")
        tok = (
            auth[7:].strip()
            if auth.lower().startswith("bearer ")
            else request.headers.get("x-api-key", "").strip()
        )
        return hmac.compare_digest(tok, self.api_key)

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        raw_path = request.url.path
        if raw_path == "/metrics":
            if not self._authorized(request):
                self.registry.inc_auth_rejection()
                return JSONResponse(status_code=401, content={"detail": "Unauthorized"})
            return PlainTextResponse(self.registry.render(), media_type="text/plain; version=0.0.4")

        remaining = self.rate_limit_rpm
        if request.method != "OPTIONS" and raw_path.startswith("/api/"):
            if not self._authorized(request):
                self.registry.inc_auth_rejection()
                return JSONResponse(status_code=401, content={"detail": "Unauthorized"})

            key = request.client.host if request.client else "local"
            now = time.monotonic()
            with self._lock:
                if len(self._hits) > _MAX_TRACKED_CLIENTS:
                    self._prune_stale_clients(now)
                q = self._hits[key]
                while q and now - q[0] >= 60.0:
                    q.popleft()
                if len(q) >= self.rate_limit_rpm:
                    self.registry.inc_rate_limited()
                    return JSONResponse(
                        status_code=429,
                        headers={"Retry-After": "60", "X-RateLimit-Remaining": "0"},
                        content={"detail": "Rate limit exceeded"},
                    )
                q.append(now)
                remaining = max(0, self.rate_limit_rpm - len(q))

        t0 = time.perf_counter()
        resp = await call_next(request)
        matched_route = request.scope.get("route")
        metric_path = str(getattr(matched_route, "path", "/unmatched"))
        self.registry.observe(
            request.method, metric_path, resp.status_code, time.perf_counter() - t0
        )
        resp.headers["X-RateLimit-Remaining"] = str(remaining)
        return resp
