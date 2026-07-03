"""
Basic smoke tests. Run with:  pytest

Note: these tests require a reachable PostgreSQL instance configured via
.env (the /health check reports "degraded" rather than failing if the DB
is unreachable, so the test only asserts the endpoint itself responds).
"""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert "service" in body
    assert "version" in body


def test_health_endpoint():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] in {"ok", "degraded"}
    assert body["database"] in {"ok", "unreachable"}


def test_forecast_request_validation_rejects_short_task():
    response = client.post("/api/v1/forecast", json={"task": "short"})
    assert response.status_code == 422
