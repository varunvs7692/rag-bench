"""Tests for RAG Prometheus /metrics, Bearer Auth, Rate Limiter, and PII Redaction."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from rag_bench.api import create_app
from rag_bench.models import RagSettings
from rag_bench.security_metrics import redact_pii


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
