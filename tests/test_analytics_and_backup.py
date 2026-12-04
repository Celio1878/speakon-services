"""Analytics, /health/ready diagnostics, and crash-safe SQLite backup/restore tests."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.analytics.router import compute_streaks
from app.cli.backup import create_backup, hold_server_lock, restore_backup
from tests.conftest import build_test_app, build_test_settings, login_via_otp


def test_compute_streaks_logic() -> None:
    today = date(2026, 12, 4)
    days = [today - timedelta(days=4), today - timedelta(days=3), today - timedelta(days=1), today]
    cur, longest = compute_streaks(days, today_local=today)
    assert cur == 2
    assert longest == 2

    # Active yesterday (gap today = 0) still retains current streak.
    cur_yest, _ = compute_streaks([today - timedelta(days=2), today - timedelta(days=1)], today_local=today)
    assert cur_yest == 2


def test_analytics_and_health_ready_endpoints(tmp_path: Path) -> None:
    app, mailer = build_test_app(tmp_path)
    client = TestClient(app)

    ready = client.get("/health/ready")
    assert ready.status_code == 200
    body = ready.json()
    assert body["sqlite"]["ok"] is True
    assert "sqlite:wal" in body["sqlite"]["detail"]
    assert body["ollama"]["available"] is True

    tokens = login_via_otp(client, mailer)
    headers = {"Authorization": f"Bearer {tokens['access_token']}"}
    client.patch("/api/me/settings", json={"timezone": "America/Sao_Paulo"}, headers=headers)
    sid = client.post("/api/sessions", json={"target_language": "en"}, headers=headers).json()["id"]
    client.post(f"/api/sessions/{sid}/turn", data={"text": "Hello tutor"}, headers=headers)

    streak = client.get("/api/analytics/streak", headers=headers).json()
    assert streak["timezone"] == "America/Sao_Paulo"
    assert streak["current_streak_days"] == 1

    speaking = client.get("/api/analytics/speaking-time", headers=headers).json()
    assert speaking["total_turns"] == 1

    pron = client.get("/api/analytics/pronunciation", headers=headers).json()
    assert pron["sample_count"] == 0


def test_backup_restore_checksum_tamper_and_server_lock(tmp_path: Path) -> None:
    cfg = build_test_settings(tmp_path)
    app, mailer = build_test_app(tmp_path, settings=cfg)
    client = TestClient(app)
    tokens = login_via_otp(client, mailer, "backup@example.invalid")
    headers = {"Authorization": f"Bearer {tokens['access_token']}"}

    backup_db, manifest = create_backup(cfg)
    assert backup_db.is_file()
    assert manifest.is_file()

    # Refuses restore while server lock is held.
    with hold_server_lock(cfg.data_dir), pytest.raises(RuntimeError, match="server is running"):
        restore_backup(cfg, backup_db)

    # Delete user, then restore cleanly after server lock released.
    assert client.delete("/api/me", headers=headers).status_code == 204
    assert client.get("/api/me", headers=headers).status_code == 401
    restore_backup(cfg, backup_db)
    app.state.engine.dispose()
    assert client.get("/api/me", headers=headers).status_code == 200

    # Tampering with backup file fails SHA-256 verification before touching DB.
    backup_db.write_bytes(b"corrupted")
    with pytest.raises(RuntimeError, match="SHA-256"):
        restore_backup(cfg, backup_db)
