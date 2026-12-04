"""Unit tests for GET /api/models endpoint."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app, get_llm_provider
from tests.fakes import FakeLLMProvider


def test_models_endpoint_lists_fake_models(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path), llm_provider=FakeLLMProvider())
    app.dependency_overrides[get_llm_provider] = lambda: FakeLLMProvider()
    client = TestClient(app)

    resp = client.get("/api/models")
    assert resp.status_code == 200
    data = resp.json()
    names = [m["name"] for m in data["models"]]
    assert "qwen3.5-fast:9b" in names
    assert "qwen3.5:9b" in names
    assert "llama3.1:latest" in names
