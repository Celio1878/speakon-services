"""Unit tests for TTS sentence chunker, disk cache, and Kokoro->Piper fallback router."""

from __future__ import annotations

from pathlib import Path

from app.core.config import Settings
from app.tts.audio_utils import raw_pcm16_to_wav_bytes
from app.tts.cache import TTSDiskCache
from app.tts.chunker import split_sentences
from app.tts.router import MultilingualTTSRouter
from tests.fakes import FakeTTSProvider


def test_sentence_chunker_handles_cjk_and_latin() -> None:
    en_chunks = split_sentences("Of course! What would you like to order today? Let's practice English.")
    assert en_chunks == ["Of course! What would you like to order today?", "Let's practice English."]
    zh_chunks = split_sentences("你好！今天天气真好。你想喝点什么？")
    assert zh_chunks == ["你好！今天天气真好。", "你想喝点什么？"]


async def test_tts_router_uses_cache_and_falls_back_to_piper(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    kokoro = FakeTTSProvider("kokoro", fail=True)
    piper = FakeTTSProvider("piper", fail=False)
    router = MultilingualTTSRouter(
        settings=settings,
        kokoro=kokoro,
        piper=piper,
        cache=TTSDiskCache(tmp_path / "cache"),
    )

    first = await router.synthesize("Hello there!", language="en")
    assert first.provider == "piper"
    assert len(piper.calls) == 1

    # Second call with identical inputs hits disk cache instead of invoking providers.
    second = await router.synthesize("Hello there!", language="en")
    assert second.provider == "cache"
    assert second.wav_bytes == first.wav_bytes
    assert len(piper.calls) == 1


async def test_tts_router_routes_german_directly_to_piper(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    kokoro = FakeTTSProvider("kokoro", fail=False)
    piper = FakeTTSProvider("piper", fail=False)
    router = MultilingualTTSRouter(settings=settings, kokoro=kokoro, piper=piper)

    chunk = await router.synthesize("Guten Tag!", language="de")
    assert chunk.provider == "piper"
    assert len(kokoro.calls) == 0


def test_raw_pcm16_resamples_to_24k_wav() -> None:
    pcm = b"\x00\x10" * 2205  # 0.1s at 22050 Hz
    wav_bytes = raw_pcm16_to_wav_bytes(pcm, source_rate=22050, target_rate=24000)
    assert wav_bytes[:4] == b"RIFF"
    assert b"WAVE" in wav_bytes[:16]
