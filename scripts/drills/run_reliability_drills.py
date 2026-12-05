"""Automated Phase 7 reliability drills for SpeakOn (runnable locally and in CI).

Drills covered:
1. SQLite WAL kill -9 crash survival + PRAGMA integrity_check.
2. Online SQLite backup -> server lock refusal guard -> wipe -> restore round-trip.
3. Ollama stopped mid-turn / circuit open -> HTTP 503 structured response (zero 500s).
4. Kokoro GPU OOM -> MIT Piper CPU failover.
5. Offline starter SQLite pack SHA-256 verification + idempotent mobile delta sync.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from app.cli.backup import create_backup, hold_server_lock, resolve_sqlite_db_path, restore_backup
from app.core.config import Settings
from app.core.db import check_db_integrity, create_db_engine, init_db
from app.core.resilience import CircuitOpenError, ProviderError
from app.db.models import ConversationSession, User
from app.llm.base import ChatMessage, ModelInfo, TModel, TutorReply
from app.main import create_app
from app.mandarin.offline_pack import build_mandarin_pack
from app.tts.audio_utils import pcm_float_to_wav_bytes
from app.tts.base import AudioChunk
from app.tts.cache import TTSDiskCache
from app.tts.router import MultilingualTTSRouter
from tests.conftest import FakeMailer, build_test_app, login_via_otp
from tests.fakes import FakeSTTProvider, FakeTTSProvider, FakeVADProvider


def drill_wal_kill9(root: Path) -> None:
    """Drill 1: Terminate WAL writer subprocess with SIGKILL and verify DB integrity & rows."""
    db_dir = root / "drill1_wal"
    db_dir.mkdir(parents=True, exist_ok=True)
    ready_file = db_dir / "ready.flag"
    child_code = f"""
import sys
from pathlib import Path
from sqlmodel import Session
from app.core.config import Settings
from app.core.db import create_db_engine, init_db
from app.db.models import ConversationSession, User

cfg = Settings(data_dir=Path({str(db_dir)!r}), secret_key="drill-secret-key")
engine = create_db_engine(cfg)
init_db(engine)
with Session(engine) as db:
    u = User(id="u-wal", email="wal@example.invalid")
    db.add(u)
    db.commit()
    for i in range(1, 21):
        db.add(ConversationSession(user_id="u-wal", target_language="zh", title=f"wal-{{i}}"))
        db.commit()
        if i == 10:
            Path({str(ready_file)!r}).write_text("ready", encoding="utf-8")
"""
    services_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(services_root)
    proc = subprocess.Popen([sys.executable, "-c", child_code], cwd=services_root, env=env)
    deadline = time.monotonic() + 15.0
    while not ready_file.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert ready_file.exists(), "Child writer did not reach ready checkpoint"
    os.kill(proc.pid, signal.SIGKILL)
    proc.wait(timeout=5)

    cfg = Settings(data_dir=db_dir, secret_key="drill-secret-key")
    engine = create_db_engine(cfg)
    try:
        ok, detail = check_db_integrity(engine)
        assert ok, f"Post-SIGKILL WAL integrity check failed: {detail}"
        with Session(engine) as db:
            rows = db.exec(select(ConversationSession)).all()
            assert len(rows) >= 10, f"Expected >= 10 surviving sessions, got {len(rows)}"
    finally:
        engine.dispose()


def drill_backup_wipe_restore(root: Path) -> None:
    """Drill 2: Online SQLite backup, lock-file guard, live wipe, SHA-256 verified restore."""
    data_dir = root / "drill2_backup"
    cfg = Settings(data_dir=data_dir, secret_key=secrets.token_hex(16))
    engine = create_db_engine(cfg)
    init_db(engine)
    with Session(engine) as db:
        db.add(User(id="u-bkp", email="backup@example.invalid"))
        db.flush()
        db.add(ConversationSession(id="s-bkp", user_id="u-bkp", target_language="zh", title="Backup Drill"))
        db.commit()
    backup_db, manifest_path = create_backup(cfg)
    assert manifest_path.is_file()
    engine.dispose()

    with hold_server_lock(data_dir):
        blocked = False
        try:
            restore_backup(cfg, backup_db)
        except RuntimeError:
            blocked = True
        assert blocked, "restore_backup must refuse while server.lock is held"

    live_db = resolve_sqlite_db_path(cfg)
    for suffix in ("", "-wal", "-shm"):
        Path(f"{live_db}{suffix}").unlink(missing_ok=True)
    assert not live_db.exists()

    restore_backup(cfg, backup_db)
    restored_engine = create_db_engine(cfg)
    try:
        ok, detail = check_db_integrity(restored_engine)
        assert ok, f"Restored DB failed integrity check: {detail}"
        with Session(restored_engine) as db:
            sess = db.get(ConversationSession, "s-bkp")
            assert sess is not None and sess.title == "Backup Drill"
    finally:
        restored_engine.dispose()


class _StoppedOllamaProvider:
    async def list_models(self) -> list[ModelInfo]:
        return []

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        model: str | None = None,
        target_language: str = "en",
        think: bool = False,
    ) -> TutorReply:
        raise ProviderError("Ollama stopped mid-turn")

    async def chat_json(
        self,
        messages: list[ChatMessage],
        response_model: type[TModel],
        *,
        model: str | None = None,
        think: bool = False,
        num_predict: int = 700,
    ) -> TModel:
        raise CircuitOpenError("Circuit breaker 'ollama' is open")


def drill_ollama_stopped_mid_turn(root: Path) -> None:
    """Drill 3: Ollama offline/circuit open returns graceful 503 with zero unhandled 500s."""
    app_dir = root / "drill3_ollama"
    cfg = Settings(data_dir=app_dir, secret_key=secrets.token_hex(16), rate_limit_enabled=False)
    mailer = FakeMailer()
    app = create_app(
        cfg,
        stt_provider=FakeSTTProvider(),
        llm_provider=_StoppedOllamaProvider(),
        tts_provider=FakeTTSProvider(),
        vad_factory=lambda: FakeVADProvider(),
        mailer=mailer,
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        tok = login_via_otp(client, mailer, "drill3@example.invalid")["access_token"]
        headers = {"Authorization": f"Bearer {tok}"}
        sess_res = client.post("/api/sessions", headers=headers, json={"target_language": "zh"})
        assert sess_res.status_code == 201
        sess_id = sess_res.json()["id"]

        for url, payload in [
            (f"/api/sessions/{sess_id}/turn", None),
            ("/api/mandarin/dissect", {"text": "我喜欢喝茶", "native_lang": "pt-BR", "hsk_level": 1}),
            ("/api/mandarin/compose", {"text": "我去公园昨天", "native_lang": "en", "hsk_level": 2}),
            ("/api/mandarin/stories/generate", {"hsk_level": 1, "topic": "tea", "length_sentences": 3}),
        ]:
            if payload is None:
                res = client.post(url, headers=headers, data={"text": "Hello"})
            else:
                res = client.post(url, headers=headers, json=payload)
            assert res.status_code == 503, f"Expected 503 for {url}, got {res.status_code}: {res.text}"
            assert res.json().get("error_code") == "provider_unavailable"


def drill_gpu_oom_piper_failover(root: Path) -> None:
    """Drill 4: Kokoro CUDA OOM fails over cleanly to CPU Piper without crashing."""

    class _OOMKokoro:
        async def synthesize(
            self,
            text: str,
            *,
            language: str,
            voice: str | None = None,
            speed: float = 1.0,
        ) -> AudioChunk:
            raise RuntimeError("CUDA out of memory")

    class _WorkingPiper:
        async def synthesize(
            self,
            text: str,
            *,
            language: str,
            voice: str | None = None,
            speed: float = 1.0,
        ) -> AudioChunk:
            wav = pcm_float_to_wav_bytes(np.zeros(1200, dtype=np.float32), sample_rate=22050)
            return AudioChunk(
                wav_bytes=wav, sample_rate=22050, voice="en_US-lessac-medium", provider="piper", text=text
            )

    async def _run() -> AudioChunk:
        router = MultilingualTTSRouter(
            Settings(data_dir=root / "drill4_tts", secret_key=secrets.token_hex(16)),
            kokoro=_OOMKokoro(),
            piper=_WorkingPiper(),
            cache=TTSDiskCache(root / "drill4_tts" / "cache"),
        )
        return await router.synthesize("Hello failover test", language="en")

    chunk = asyncio.run(_run())
    assert chunk.provider == "piper"
    assert chunk.wav_bytes[:4] == b"RIFF"


def drill_mobile_sync_and_pack_checksum(root: Path) -> None:
    """Drill 5: Offline starter pack SHA-256 verification and idempotent delta sync replay."""
    app_dir = root / "drill5_sync"
    app, mailer = build_test_app(app_dir)
    pack_path = app_dir / "mandarin_packs" / "starter_hsk12.sqlite"
    manifest = build_mandarin_pack(app.state.engine, pack_path, tier="starter")
    assert manifest["integrity"] == "ok"
    actual_sha = hashlib.sha256(pack_path.read_bytes()).hexdigest()
    assert actual_sha == manifest["sha256"]

    batch_payload: dict[str, Any] = {
        "review_logs": [
            {
                "id": "drill-rev-002",
                "item_type": "hanzi",
                "target_key": "茶",
                "rating": 3,
                "review_duration_ms": 1400,
                "reviewed_at": "2026-12-03T12:00:00Z",
                "hsk_level": 1,
            },
            {
                "id": "drill-rev-001",
                "item_type": "hanzi",
                "target_key": "茶",
                "rating": 2,
                "review_duration_ms": 1800,
                "reviewed_at": "2026-12-02T12:00:00Z",
                "hsk_level": 1,
            },
        ],
        "writing_attempts": [
            {
                "id": "drill-write-001",
                "char": "十",
                "mode": "guided",
                "accuracy_score": 96.0,
                "mistakes_count": 0,
                "strokes_completed": 2,
                "duration_ms": 1100,
            }
        ],
    }

    with TestClient(app) as client:
        tok = login_via_otp(client, mailer, "drill5@example.invalid")["access_token"]
        headers = {"Authorization": f"Bearer {tok}"}

        first = client.post("/api/mandarin/sync", headers=headers, json=batch_payload)
        assert first.status_code == 200
        first_body = first.json()
        assert first_body["ingested"]["review_logs"] == 2
        assert first_body["ingested"]["writing_attempts"] == 1
        due_first = first_body["study_items"][0]["due_at"]

        second = client.post("/api/mandarin/sync", headers=headers, json=batch_payload)
        assert second.status_code == 200
        second_body = second.json()
        assert second_body["ingested"]["review_logs"] == 0
        assert second_body["ingested"]["writing_attempts"] == 0
        assert second_body["study_items"][0]["due_at"] == due_first


def main() -> None:
    drills = [
        ("1. SQLite WAL kill -9 crash survival", drill_wal_kill9),
        ("2. Online backup -> lock guard -> wipe -> restore", drill_backup_wipe_restore),
        ("3. Ollama stopped mid-turn -> graceful 503", drill_ollama_stopped_mid_turn),
        ("4. Kokoro GPU OOM -> CPU Piper failover", drill_gpu_oom_piper_failover),
        ("5. Offline starter pack checksum & idempotent delta sync", drill_mobile_sync_and_pack_checksum),
    ]
    with tempfile.TemporaryDirectory(prefix="speakon-drills-") as tmp:
        root = Path(tmp)
        for label, fn in drills:
            t0 = time.perf_counter()
            fn(root)
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            print(f"[PASS] {label} ({ms} ms)")
    print("ALL 5 RELIABILITY DRILLS PASSED CLEANLY.")


if __name__ == "__main__":
    main()
