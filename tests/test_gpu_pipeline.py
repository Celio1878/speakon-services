"""GPU regression, RTX 3070 benchmark, and synthetic-TTS STT golden suites.

NOTE: Synthetic TTS clips validate multilingual pipeline integration and regression stability;
they do not replace human speaker accuracy testing (place optional recordings under tests/golden/local/).
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np
import pytest

from app.core.config import get_settings
from app.stt.faster_whisper import FasterWhisperSTTProvider
from app.tts.kokoro_provider import KokoroTTSProvider
from app.tts.piper_provider import PiperTTSProvider
from app.tts.router import MultilingualTTSRouter
from app.vad.silero import SileroVADProvider
from scripts.bench_turn import TURN_LATENCY_BUDGET_MS, VRAM_DELTA_BUDGET_GB, run_benchmark


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"[^\w\s]", "", decomposed).strip()


def _edit_distance(seq_a: list[str], seq_b: list[str]) -> int:
    dp = list(range(len(seq_b) + 1))
    for i, tok_a in enumerate(seq_a, start=1):
        prev = dp[0]
        dp[0] = i
        for j, tok_b in enumerate(seq_b, start=1):
            cur = dp[j]
            if tok_a == tok_b:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def _error_rate(reference: str, hypothesis: str, *, char_level: bool = False) -> float:
    ref_norm = _normalize(reference).replace(" ", "") if char_level else _normalize(reference)
    hyp_norm = _normalize(hypothesis).replace(" ", "") if char_level else _normalize(hypothesis)
    ref_tokens = list(ref_norm) if char_level else ref_norm.split()
    hyp_tokens = list(hyp_norm) if char_level else hyp_norm.split()
    if not ref_tokens:
        return 0.0
    return _edit_distance(ref_tokens, hyp_tokens) / len(ref_tokens)


@pytest.mark.gpu
async def test_rtx3070_vram_and_latency_budget() -> None:
    report = await run_benchmark()
    assert report.vram_delta_gb < VRAM_DELTA_BUDGET_GB, (
        f"SpeakOn VRAM delta {report.vram_delta_gb} GB exceeded {VRAM_DELTA_BUDGET_GB} GB"
    )
    assert report.total_ms < TURN_LATENCY_BUDGET_MS, (
        f"Turn latency {report.total_ms} ms exceeded {TURN_LATENCY_BUDGET_MS} ms"
    )


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("lang", "phrase", "max_err", "char_level"),
    [
        ("en", "Please tell me where the nearest train station is.", 0.25, False),
        ("es", "Quisiera un café con leche por favor.", 0.25, False),
        ("zh", "你好，我想点一杯热咖啡。", 0.30, True),
        ("pt", "Olá, eu gostaria de praticar português hoje.", 0.35, False),
        ("de", "Guten Tag, ich möchte einen Kaffee bestellen.", 0.35, False),
        ("it", "Buongiorno, vorrei un caffè per favore.", 0.35, False),
        ("fr", "Bonjour, je voudrais un café s'il vous plaît.", 0.35, False),
    ],
)
async def test_golden_synthetic_stt_roundtrip(lang: str, phrase: str, max_err: float, char_level: bool) -> None:
    cfg = get_settings()
    router = MultilingualTTSRouter(cfg, kokoro=KokoroTTSProvider(cfg), piper=PiperTTSProvider(cfg))
    stt = FasterWhisperSTTProvider(cfg)

    audio = await router.synthesize(phrase, language=lang)
    transcript = await stt.transcribe(audio.wav_bytes, language_hint=lang, model_size="small")
    err = _error_rate(phrase, transcript.text, char_level=char_level)
    assert err <= max_err, f"[{lang}] error={err:.2f} > {max_err} | ref={phrase!r} hyp={transcript.text!r}"


@pytest.mark.gpu
async def test_silero_vad_detects_speech_start_and_end() -> None:
    cfg = get_settings()
    kokoro = KokoroTTSProvider(cfg)
    chunk = await kokoro.synthesize("Testing voice activity detection.", language="en")

    # Decode to 16 kHz float32 via PyAV helper, surround with silence.
    from app.stt.faster_whisper import decode_audio_to_16k_mono

    speech = decode_audio_to_16k_mono(chunk.wav_bytes)
    silence = np.zeros(16000, dtype=np.float32)  # 1.0 s silence (> 600 ms threshold)
    stream = np.concatenate([silence[:8192], speech, silence])

    vad = SileroVADProvider(min_silence_duration_ms=600)
    events = []
    for idx in range(0, len(stream) - 512 + 1, 512):
        ev = vad.process_frame(stream[idx : idx + 512])
        if ev is not None:
            events.append(ev.event)

    assert "speech_start" in events
    assert "speech_end" in events
