"""Tests for RAG Prometheus /metrics, Bearer Auth, Rate Limiter, and PII Redaction."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag_bench.api import create_app
from rag_bench.ingest import ingest_path
from rag_bench.models import RagSettings
from rag_bench.security_metrics import RagPrometheusRegistry, RagSecurityMiddleware, redact_pii


def test_rag_pii_auth_rate_limit_and_metrics(tmp_path: Path) -> None:
    masked, labels = redact_pii("Contact bob@corp.io phone 415-555-1212 key ghp_0123456789abcdef01")
    assert "[REDACTED_EMAIL]" in masked
    assert "[REDACTED_PHONE]" in masked
    assert "[REDACTED_API_SECRET]" in masked
    assert set(labels) >= {"EMAIL", "PHONE", "API_SECRET"}

    app = create_app(
        RagSettings(
            db_path=str(tmp_path / "rag.db"),
            api_key="rag-secret",
            rate_limit_rpm=2,
        )
    )
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.get("/metrics").status_code == 401
    assert client.get("/api/cache/stats").status_code == 401

    h = {"Authorization": "Bearer rag-secret"}
    assert client.post("/api/ingest", headers=h, json={"path": "../../etc"}).status_code == 403
    r1 = client.post(
        "/api/query",
        headers=h,
        json={
            "query": "email alice@corp.io about Kafka CooperativeStickyAssignor",
            "use_cache": False,
        },
    )
    assert r1.status_code == 200
    assert client.get("/api/cache/stats", headers=h).status_code == 429
    assert client.get("/unmatched_probe_xyz").status_code == 404

    metrics = client.get("/metrics", headers=h)
    assert metrics.status_code == 200
    assert 'pii_redactions_total{service="rag-bench"} 1' in metrics.text
    assert 'path="/api/ingest"' in metrics.text
    assert 'path="/unmatched"' in metrics.text
    assert "unmatched_probe_xyz" not in metrics.text
    assert "security_rate_limited_total" in metrics.text

    fresh_app = create_app(RagSettings(db_path=str(tmp_path / "rag2.db")))
    fresh_client = TestClient(fresh_app)
    assert (
        fresh_client.post(
            "/api/ingest/upload",
            files={"file": ("../../etc/passwd", b"bad", "text/plain")},
        ).status_code
        == 403
    )
    a = fresh_client.post(
        "/api/query",
        json={"query": "How to index a skewed Postgres jobs table?", "strategy": "bm25"},
    ).json()
    b = fresh_client.post(
        "/api/query",
        json={"query": "How to index a skewed Postgres jobs table?", "strategy": "colbert_maxsim"},
    ).json()
    assert a["strategy"] == "bm25"
    assert b["strategy"] == "colbert_maxsim"
    assert b["cache_hit"] is False


def test_ingest_validation_and_missing_target(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    app = create_app(
        RagSettings(db_path=str(tmp_path / "val.db"), allowed_ingest_root=str(allowed))
    )
    client = TestClient(app)
    assert client.post("/api/ingest", json={"path": "does_not_exist.md"}).status_code == 404
    assert client.post("/api/ingest", json={"path": "ok.md\x00.txt"}).status_code == 403
    assert client.post("/api/ingest", json={"path": "   "}).status_code == 400


def test_ingest_symlink_escape_protection(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    (allowed / "ok.md").write_text("# Allowed Note\n\nSafe content.\n", encoding="utf-8")
    secret_file = outside / "secret.md"
    secret_file.write_text("# Secret\n\nDo not leak.\n", encoding="utf-8")
    nested = allowed / "sub"
    nested.mkdir()
    link_escape = nested / "escape.md"
    try:
        link_escape.symlink_to(secret_file)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this host.")

    # Direct symlink escape through ingest_path raises PermissionError
    with pytest.raises(PermissionError):
        ingest_path(link_escape, allowed_root=allowed)

    # Directory ingestion skips symlinks resolving outside the allowed root
    docs = ingest_path(allowed, allowed_root=allowed)
    assert [d.doc_id for d in docs] == ["ok"]

    app = create_app(
        RagSettings(db_path=str(tmp_path / "sym.db"), allowed_ingest_root=str(allowed))
    )
    client = TestClient(app)
    assert client.post("/api/ingest", json={"path": str(link_escape)}).status_code == 403


def test_upload_allowlist_size_limit_and_sanitization(tmp_path: Path) -> None:
    app = create_app(
        RagSettings(
            db_path=str(tmp_path / "upload.db"),
            max_upload_bytes=64,
        )
    )
    client = TestClient(app)

    assert (
        client.post(
            "/api/ingest/upload",
            files={"file": ("script.sh", b"echo hi", "text/plain")},
        ).status_code
        == 415
    )
    assert (
        client.post(
            "/api/ingest/upload",
            files={"file": ("C:evil.md", b"hi", "text/markdown")},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/ingest/upload",
            files={"file": ("note.md\x00.txt", b"hi", "text/plain")},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/ingest/upload",
            files={"file": ("big.md", b"x" * 65, "text/markdown")},
        ).status_code
        == 413
    )
    ok = client.post(
        "/api/ingest/upload",
        files={"file": ("runbook.md", b"# Runbook\n\nSafe body.\n", "text/markdown")},
    )
    assert ok.status_code == 200
    assert ok.json()["filename"] == "runbook.md"
    assert ok.json()["ingested_docs"] == 1


def test_crag_pii_redaction_and_modern_secret_patterns(tmp_path: Path) -> None:
    masked, labels = redact_pii(
        "openai sk-proj-0123456789abcdef_xyz gemini AIzaSyA1234567890abcdef1234567890abc"
    )
    assert "sk-proj-" not in masked
    assert "AIzaSyA" not in masked
    assert masked.count("[REDACTED_API_SECRET]") == 2
    assert "API_SECRET" in labels

    app = create_app(RagSettings(db_path=str(tmp_path / "crag.db")))
    client = TestClient(app)
    resp = client.post(
        "/api/crag",
        json={"query": "email sec@corp.io about Postgres partial index"},
    )
    assert resp.status_code == 200
    assert "sec@corp.io" not in resp.text
    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert 'pii_redactions_total{service="rag-bench"} 1' in metrics.text


def test_cors_wildcard_disables_credentials_and_metrics_method_cardinality(tmp_path: Path) -> None:
    wildcard_app = create_app(
        RagSettings(db_path=str(tmp_path / "cors1.db"), cors_origins=["*"])
    )
    wc_client = TestClient(wildcard_app)
    preflight = wc_client.options(
        "/api/cache/stats",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert preflight.headers.get("access-control-allow-credentials") != "true"

    explicit_app = create_app(
        RagSettings(
            db_path=str(tmp_path / "cors2.db"),
            cors_origins=["http://127.0.0.1:3000"],
        )
    )
    ex_client = TestClient(explicit_app)
    ex_preflight = ex_client.options(
        "/api/cache/stats",
        headers={
            "Origin": "http://127.0.0.1:3000",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert ex_preflight.headers.get("access-control-allow-credentials") == "true"

    reg = RagPrometheusRegistry()
    reg.observe("BOGUS_VERB", "/unmatched", 405, 0.01)
    rendered = reg.render()
    assert 'method="OTHER"' in rendered
    assert "BOGUS_VERB" not in rendered


def test_rate_limiter_prunes_stale_clients() -> None:
    reg = RagPrometheusRegistry()
    mw = RagSecurityMiddleware(app=object(), registry=reg, rate_limit_rpm=5)
    mw._hits["10.0.0.1"] = deque([0.0])
    mw._hits["10.0.0.2"] = deque([100.0])
    mw._prune_stale_clients(now=110.0)
    assert "10.0.0.1" not in mw._hits
    assert "10.0.0.2" in mw._hits
