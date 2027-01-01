"""REST/WS voice turn tests, Mandarin Pinyin persistence, audio Range, and abuse limits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.tts.audio_utils import pcm_float_to_wav_bytes
from tests.conftest import build_test_app, build_test_settings, login_via_otp


def test_roleplay_seeds_and_text_voice_turns_with_isolation_and_range(tmp_path: Path) -> None:
    app, mailer = build_test_app(tmp_path)
    client = TestClient(app)

    # Tier 1 + Tier 2 presets are seeded idempotently.
    zh_roles = client.get("/api/roleplays", params={"language": "zh"}).json()
    de_roles = client.get("/api/roleplays", params={"language": "de"}).json()
    assert len(zh_roles) == 6
    assert len(de_roles) >= 1

    user_a = login_via_otp(client, mailer, "alice@example.invalid")
    user_b = login_via_otp(client, mailer, "bob@example.invalid")
    headers_a = {"Authorization": f"Bearer {user_a['access_token']}"}
    headers_b = {"Authorization": f"Bearer {user_b['access_token']}"}

    sess = client.post(
        "/api/sessions",
        json={"target_language": "zh", "roleplay_preset_id": zh_roles[0]["id"]},
        headers=headers_a,
    ).json()
    session_id = sess["id"]

    # Audio turn persists user audio, tutor TTS audio, pronunciation score, and Mandarin Pinyin.
    wav = pcm_float_to_wav_bytes(np.zeros(8000, dtype=np.float32), sample_rate=16000)
    turn_resp = client.post(
        f"/api/sessions/{session_id}/turn",
        files={"audio": ("speech.wav", wav, "audio/wav")},
        headers=headers_a,
    )
    assert turn_resp.status_code == 200
    turn_data = turn_resp.json()
    assert turn_data["hanzi"] == "你好！今天怎么样？"
    assert turn_data["pinyin"] is not None and "nǐ" in turn_data["pinyin"].lower()
    assert turn_data["pronunciation"]["overall_score"] == 95.0
    audio_url = turn_data["assistant_audio_urls"][0]

    # Owner audio GET + HTTP 206 Range request succeed.
    full_audio = client.get(audio_url, headers=headers_a)
    assert full_audio.status_code == 200
    assert full_audio.headers.get("accept-ranges") == "bytes"
    partial = client.get(audio_url, headers={**headers_a, "Range": "bytes=0-43"})
    assert partial.status_code == 206
    assert len(partial.content) == 44
    assert partial.headers["content-range"].startswith("bytes 0-43/")

    # Another user gets 404 on both session and audio.
    assert client.get(f"/api/sessions/{session_id}", headers=headers_b).status_code == 404
    assert client.get(audio_url, headers=headers_b).status_code == 404

    # Detail endpoint replays persisted turns cleanly (Turn 0 roleplay auto-greeting + Turn 1 user turn).
    detail = client.get(f"/api/sessions/{session_id}", headers=headers_a)
    assert detail.status_code == 200
    assert len(detail.json()["turns"]) == 2
    assert detail.json()["turns"][0]["user_text"] == ""
    assert detail.json()["turns"][1]["user_text"] == "Hello world"


def test_oversize_audio_returns_413_and_turn_rate_limit_returns_429(tmp_path: Path) -> None:
    cfg = build_test_settings(tmp_path, max_audio_bytes=1024)
    app, mailer = build_test_app(tmp_path, settings=cfg)
    client = TestClient(app)

    tokens = login_via_otp(client, mailer)
    headers = {"Authorization": f"Bearer {tokens['access_token']}"}
    session_id = client.post("/api/sessions", json={"target_language": "en"}, headers=headers).json()["id"]

    too_big = b"RIFF" + (b"\x00" * 2048)
    oversize_resp = client.post(
        f"/api/sessions/{session_id}/turn",
        files={"audio": ("big.wav", too_big, "audio/wav")},
        headers=headers,
    )
    assert oversize_resp.status_code == 413

    # Exceeding 30 turns/minute triggers 429 (reset limiter so the 413 request doesn't pre-consume a slot).
    app.state.rate_limiter.reset()
    for _ in range(30):
        r = client.post(f"/api/sessions/{session_id}/turn", data={"text": "Hello"}, headers=headers)
        assert r.status_code == 200
    rate_limited = client.post(f"/api/sessions/{session_id}/turn", data={"text": "Hello"}, headers=headers)
    assert rate_limited.status_code == 429


def test_websocket_voice_ptt_hands_free_and_barge_in(tmp_path: Path) -> None:
    app, mailer = build_test_app(tmp_path)
    client = TestClient(app)
    tokens = login_via_otp(client, mailer)
    headers = {"Authorization": f"Bearer {tokens['access_token']}"}
    session_id = client.post("/api/sessions", json={"target_language": "en"}, headers=headers).json()["id"]

    # Bad first auth message closes with 4401.
    with client.websocket_connect(f"/ws/sessions/{session_id}/voice") as ws:
        ws.send_json({"type": "auth", "token": "bad-token"})
        msg = ws.receive()
        assert msg["type"] == "websocket.close"
        assert msg["code"] == 4401

    # Push-to-talk PCM16 turn -> stt.final -> llm.reply -> tts.chunk + binary -> turn.done.
    pcm16 = (np.ones(8000, dtype=np.int16) * 500).tobytes()
    with client.websocket_connect(f"/ws/sessions/{session_id}/voice") as ws:
        ws.send_json({"type": "auth", "token": tokens["access_token"], "hands_free": False})
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        ws.send_bytes(pcm16)
        ws.send_json({"type": "end"})

        events: list[str] = []
        binary_chunks = 0
        while True:
            frame = ws.receive()
            if "text" in frame and frame["text"]:
                payload = frame["text"]
                assert isinstance(payload, str)
                import json

                data = json.loads(payload)
                events.append(data["type"])
                if data["type"] == "turn.done":
                    break
            elif "bytes" in frame and frame["bytes"]:
                binary_chunks += 1

        assert events == ["stt.final", "llm.reply", "tts.chunk", "tts.chunk", "turn.done"]
        assert binary_chunks == 2

        # Barge-in cancel works cleanly.
        ws.send_json({"type": "cancel"})
        cancelled = ws.receive_json()
        assert cancelled["type"] == "cancelled"

    # Hands-free VAD auto-triggers turn after speech + >=600 ms silence.
    with client.websocket_connect(f"/ws/sessions/{session_id}/voice") as ws:
        ws.send_json({"type": "auth", "token": tokens["access_token"], "hands_free": True})
        assert ws.receive_json()["type"] == "ready"
        speech = (np.ones(512, dtype=np.int16) * 4000).tobytes()
        silence = np.zeros(512, dtype=np.int16).tobytes()
        ws.send_bytes(speech * 3)
        ws.send_bytes(silence * 20)  # 20 * 32 ms = 640 ms

        saw_done = False
        for _ in range(10):
            frame = ws.receive()
            if frame.get("text") and '"turn.done"' in frame["text"]:
                saw_done = True
                break
        assert saw_done

    # Hands-free VAD drops leading idle silence cleanly via bounded pre-roll.
    with client.websocket_connect(f"/ws/sessions/{session_id}/voice") as ws:
        ws.send_json({"type": "auth", "token": tokens["access_token"], "hands_free": True})
        assert ws.receive_json()["type"] == "ready"
        speech = (np.ones(512, dtype=np.int16) * 4000).tobytes()
        silence = np.zeros(512, dtype=np.int16).tobytes()
        ws.send_bytes(silence * 40)
        ws.send_bytes(speech * 3)
        ws.send_bytes(silence * 20)

        saw_done_after_idle = False
        for _ in range(10):
            frame = ws.receive()
            if frame.get("text") and '"turn.done"' in frame["text"]:
                saw_done_after_idle = True
                break
        assert saw_done_after_idle

    # Provider failure inside WS turn forwards structured error event to client.
    from app.core.resilience import ProviderError

    async def _fail_chat(*_args: object, **_kwargs: object) -> object:
        raise ProviderError("Ollama stopped during WS turn")

    orig_chat = app.state.llm_provider.chat
    app.state.llm_provider.chat = _fail_chat
    try:
        with client.websocket_connect(f"/ws/sessions/{session_id}/voice") as ws:
            ws.send_json({"type": "auth", "token": tokens["access_token"], "hands_free": False})
            assert ws.receive_json()["type"] == "ready"
            ws.send_bytes(pcm16)
            ws.send_json({"type": "end"})
            saw_error = False
            for _ in range(6):
                frame = ws.receive()
                if frame.get("text") and json.loads(frame["text"]).get("type") == "error":
                    saw_error = True
                    break
            assert saw_error
    finally:
        app.state.llm_provider.chat = orig_chat
