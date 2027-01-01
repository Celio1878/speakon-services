"""Tests for multi-voice catalog, preview cache, assist endpoint, roleplay auto-greet, and insights."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.core import cuda
from app.tts.audio_dsp import normalize_and_trim_pcm, resample_pcm_bandlimited
from app.tts.voice_catalog import kokoro_lang_code_for_voice, list_voices, resolve_voice
from tests.conftest import build_test_app, login_via_otp


def test_cuda_discover_handles_missing_nvidia_namespace(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    def _raise_missing(name: str) -> None:
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(cuda.importlib.util, "find_spec", _raise_missing)
    assert cuda._discover_nvidia_lib_dirs() == []


def test_voice_catalog_and_dsp_helpers() -> None:
    en_voices = list_voices("en")
    assert any(v.id == "bf_emma" for v in en_voices)
    assert resolve_voice("en", "bf_emma") == "bf_emma"
    assert resolve_voice("en", "nonexistent") == "af_heart"
    assert kokoro_lang_code_for_voice("en", "bf_emma") == "b"
    assert kokoro_lang_code_for_voice("en", "af_heart") == "a"

    raw = np.concatenate([np.zeros(4000), np.sin(np.linspace(0, 20, 4800)) * 0.2, np.zeros(4000)]).astype(np.float32)
    trimmed = normalize_and_trim_pcm(raw, sample_rate=24000)
    assert trimmed.size < raw.size
    assert float(np.max(np.abs(trimmed))) == np.float32(0.6)
    resampled = resample_pcm_bandlimited(trimmed, source_rate=22050, target_rate=24000)
    assert resampled.size > 0


def test_voices_preview_settings_assist_and_insights(tmp_path: Path) -> None:
    app, mailer = build_test_app(tmp_path)
    with TestClient(app) as client:
        auth = login_via_otp(client, mailer, email="coach@example.invalid")
        headers = {"Authorization": f"Bearer {auth['access_token']}"}

        voices_res = client.get("/api/voices", params={"language": "en"})
        assert voices_res.status_code == 200
        assert len(voices_res.json()) >= 5

        preview_res = client.post("/api/voices/preview", json={"language": "en", "voice": "bf_emma"})
        assert preview_res.status_code == 200
        assert preview_res.headers["content-type"].startswith("audio/wav")
        assert preview_res.headers.get("x-speakon-voice") == "bf_emma"
        assert preview_res.headers.get("x-speakon-provider")
        assert preview_res.headers.get("x-speakon-fallback") in {"true", "false"}
        assert preview_res.headers.get("x-speakon-cache") in {"hit", "miss"}
        assert preview_res.content[:4] == b"RIFF"

        patch_res = client.patch(
            "/api/me/settings",
            headers=headers,
            json={
                "pinyin_mode": "hanzi",
                "vad_patience": "patient",
                "stt_model_size": "medium",
                "voice_preferences": {"en": "bf_emma"},
            },
        )
        assert patch_res.status_code == 200
        assert patch_res.json()["pinyin_mode"] == "hanzi"
        assert patch_res.json()["vad_patience"] == "patient"
        assert patch_res.json()["voice_preferences"]["en"] == "bf_emma"

        rp_res = client.get("/api/roleplays", params={"language": "en"})
        preset_id = rp_res.json()[0]["id"]
        sess_res = client.post(
            "/api/sessions", headers=headers, json={"roleplay_preset_id": preset_id, "auto_greet": True}
        )
        assert sess_res.status_code == 201
        session_id = sess_res.json()["id"]

        detail_res = client.get(f"/api/sessions/{session_id}", headers=headers)
        assert detail_res.status_code == 200
        assert len(detail_res.json()["turns"]) == 1
        assert detail_res.json()["turns"][0]["user_text"] == ""

        turn_res = client.post(
            f"/api/sessions/{session_id}/turn", headers=headers, data={"text": "I wake up at seven."}
        )
        assert turn_res.status_code == 200

        hint_res = client.post(f"/api/sessions/{session_id}/assist", headers=headers, json={"mode": "hint"})
        assert hint_res.status_code == 200
        assert len(hint_res.json()["hints"]) == 3

        simp_res = client.post(f"/api/sessions/{session_id}/assist", headers=headers, json={"mode": "simplify"})
        assert simp_res.status_code == 200
        assert simp_res.json()["simplified_reply"]

        insights_res = client.get("/api/analytics/insights", headers=headers)
        assert insights_res.status_code == 200
        body = insights_res.json()
        assert body["total_turns"] >= 1
        assert "quality_score" in body
        assert "recommendations" in body
