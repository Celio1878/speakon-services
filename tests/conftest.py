"""Shared test helpers, in-memory Mailer fake, and isolated FastAPI factory."""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from tests.fakes import FakeLLMProvider, FakeSTTProvider, FakeTTSProvider, FakeVADProvider


class FakeMailer:
    """In-memory Mailer capturing sent OTP challenges."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []

    async def send_otp(self, recipient: str, code: str) -> None:
        self.sent.append((recipient, code))


def build_test_settings(tmp_path: Path, **overrides: Any) -> Settings:
    """Build isolated Settings storing SQLite and audio inside tmp_path."""
    defaults: dict[str, Any] = {
        "data_dir": tmp_path,
        "secret_key": secrets.token_hex(32),
        "rate_limit_enabled": True,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def build_test_app(
    tmp_path: Path,
    *,
    settings: Settings | None = None,
    mailer: FakeMailer | None = None,
    stt: FakeSTTProvider | None = None,
    llm: FakeLLMProvider | None = None,
    tts: FakeTTSProvider | None = None,
    oauth_verifier: Any = None,
) -> tuple[FastAPI, FakeMailer]:
    """Create a FastAPI app wired with isolated SQLite WAL and fake AI/mail providers."""
    cfg = settings or build_test_settings(tmp_path)
    fake_mailer = mailer or FakeMailer()
    app = create_app(
        cfg,
        stt_provider=stt or FakeSTTProvider(),
        llm_provider=llm or FakeLLMProvider(),
        tts_provider=tts or FakeTTSProvider(),
        vad_factory=lambda: FakeVADProvider(),
        mailer=fake_mailer,
        oauth_verifier=oauth_verifier,
    )
    return app, fake_mailer


def login_via_otp(client: TestClient, mailer: FakeMailer, email: str = "learner@example.invalid") -> dict[str, Any]:
    """Authenticate via passwordless Email OTP and return full TokenResponse JSON."""
    start_resp = client.post("/api/auth/email/start", json={"email": email})
    assert start_resp.status_code == 202
    _, code = mailer.sent[-1]
    verify_resp = client.post("/api/auth/email/verify", json={"email": email, "code": code})
    assert verify_resp.status_code == 200
    body: dict[str, Any] = verify_resp.json()
    return body
