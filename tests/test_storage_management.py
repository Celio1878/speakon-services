"""Tests for TTS cache LRU/TTL eviction, session-delete WAV cleanup, and storage API."""

from __future__ import annotations

import os
import time
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

from app.tts.cache import TTSDiskCache
from tests.conftest import build_test_app, login_via_otp


def test_tts_cache_purges_legacy_v1_and_enforces_lru_cap(tmp_path: Path) -> None:
    cache_dir = tmp_path / "tts_cache"
    cache_dir.mkdir(parents=True)
    legacy = cache_dir / "legacyhash123.wav"
    legacy.write_bytes(b"old-v1-data")

    cache = TTSDiskCache(cache_dir, max_bytes=200, max_age_days=30)
    cache.put(text="one", language="en", voice="af_heart", speed=1.0, provider="kokoro", wav_bytes=b"a" * 90)
    time.sleep(0.02)
    cache.put(text="two", language="en", voice="af_heart", speed=1.0, provider="kokoro", wav_bytes=b"b" * 90)
    assert not legacy.exists()

    # Touch "one" so "two" becomes oldest and gets evicted when "three" is written.
    assert cache.get(text="one", language="en", voice="af_heart", speed=1.0, provider="kokoro") == b"a" * 90
    time.sleep(0.02)
    cache.put(text="three", language="en", voice="af_heart", speed=1.0, provider="kokoro", wav_bytes=b"c" * 90)

    count, total = cache.stats()
    assert count == 2
    assert total <= 200
    assert cache.get(text="one", language="en", voice="af_heart", speed=1.0, provider="kokoro") is not None
    assert cache.get(text="two", language="en", voice="af_heart", speed=1.0, provider="kokoro") is None

    # Expired TTL entry is evicted cleanly.
    expired_path = next(cache_dir.glob("v2-*.wav"))
    old_ts = time.time() - (45 * 86400)
    os.utime(expired_path, (old_ts, old_ts))
    deleted, _ = cache.evict_if_needed()
    assert deleted == 1


def test_storage_api_lifecycle_and_session_delete_cleans_wavs(tmp_path: Path) -> None:
    app, mailer = build_test_app(tmp_path)
    with TestClient(app) as client:
        auth = login_via_otp(client, mailer, email="storage@example.invalid")
        headers = {"Authorization": f"Bearer {auth['access_token']}"}
        user_id = auth["user"]["id"]

        patch_res = client.patch("/api/me/settings", headers=headers, json={"audio_retention_days": 30})
        assert patch_res.status_code == 200
        assert patch_res.json()["audio_retention_days"] == 30

        sess = client.post("/api/sessions", headers=headers, json={"target_language": "en"}).json()
        sid = sess["id"]
        turn = client.post(f"/api/sessions/{sid}/turn", headers=headers, data={"text": "Hello storage test!"}).json()
        assert len(turn["assistant_audio_urls"]) >= 1

        # Create an orphan WAV inside the user's audio dir and a cached TTS WAV.
        orphan = tmp_path / "audio" / user_id / f"{uuid4()}.wav"
        orphan.write_bytes(b"RIFForphan")
        cache_dir = tmp_path / "tts_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / "v2-sample.wav").write_bytes(b"RIFFcached")

        summary = client.get("/api/storage/summary", headers=headers).json()
        assert summary["sessions_count"] == 1
        assert summary["turns_count"] == 1
        assert summary["orphaned_audio_files"] == 1
        assert summary["tts_cache_files"] >= 1

        sweep = client.post("/api/storage/sweep-orphans", headers=headers).json()
        assert sweep["files_deleted"] == 1
        assert not orphan.exists()

        # Prune audio (older_than_days=0) deletes WAVs but keeps the transcript intact.
        pruned = client.post("/api/storage/prune-audio", headers=headers, json={"older_than_days": 0}).json()
        assert pruned["files_deleted"] >= 1
        assert pruned["turns_updated"] == 1
        detail = client.get(f"/api/sessions/{sid}", headers=headers).json()
        assert len(detail["turns"]) == 1
        assert detail["turns"][0]["assistant_audio_urls"] == []

        cleared = client.post("/api/storage/clear-tts-cache", headers=headers).json()
        assert cleared["files_deleted"] >= 1

        # New turn + deleting the session unlinks its WAVs immediately.
        t2 = client.post(f"/api/sessions/{sid}/turn", headers=headers, data={"text": "Delete me cleanly."}).json()
        wav_id = t2["assistant_audio_urls"][0].rsplit("/", 1)[-1]
        wav_path = tmp_path / "audio" / user_id / f"{wav_id}.wav"
        assert wav_path.is_file()
        del_res = client.delete(f"/api/sessions/{sid}", headers=headers)
        assert del_res.status_code == 204
        assert not wav_path.exists()
