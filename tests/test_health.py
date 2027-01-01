"""Health, CORS, and Private Network Access tests."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def test_health_ok(tmp_path: Path) -> None:
    client = TestClient(create_app(Settings(data_dir=tmp_path)))
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "speakon-services"


def test_health_ready_exposes_tts_capability_flags(tmp_path: Path) -> None:
    client = TestClient(create_app(Settings(data_dir=tmp_path)))
    resp = client.get("/health/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert "kokoro_ready" in body["tts"]
    assert "pyav_ready" in body["tts"]
    assert "ai_extra_installed" in body["tts"]
    assert "faster_whisper_ready" in body["stt"]


def test_cors_and_pna_headers_for_allowed_origin(tmp_path: Path) -> None:
    client = TestClient(create_app(Settings(data_dir=tmp_path)))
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


def test_cors_rejects_foreign_origin(tmp_path: Path) -> None:
    client = TestClient(create_app(Settings(data_dir=tmp_path)))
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
