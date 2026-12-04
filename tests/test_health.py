"""Health, CORS, and Private Network Access tests."""

from fastapi.testclient import TestClient

from app.main import create_app


def test_health_ok() -> None:
    client = TestClient(create_app())
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "speakon-services"


def test_cors_and_pna_headers_for_allowed_origin() -> None:
    client = TestClient(create_app())
    resp = client.options(
        "/health",
        headers={
            "Origin": "https://aldeon.app",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Private-Network": "true",
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "https://aldeon.app"
    assert resp.headers.get("access-control-allow-private-network") == "true"


def test_cors_rejects_foreign_origin() -> None:
    client = TestClient(create_app())
    resp = client.options(
        "/health",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Private-Network": "true",
        },
    )
    assert "access-control-allow-origin" not in resp.headers
    assert "access-control-allow-private-network" not in resp.headers
