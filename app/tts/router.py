"""Multilingual TTS router combining Kokoro GPU, MIT Piper CPU fallback, disk cache, and streaming."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

import structlog

from app.core.config import Settings, get_settings
from app.tts.base import AudioChunk
from app.tts.cache import TTSDiskCache
from app.tts.chunker import split_sentences
from app.tts.kokoro_provider import KokoroTTSProvider
from app.tts.piper_provider import PiperTTSProvider
from app.tts.voice_catalog import resolve_voice

_logger = structlog.get_logger(__name__)


class SingleShotTTS(Protocol):
    """Protocol for underlying single-chunk TTS engines."""

    async def synthesize(
        self,
        text: str,
        *,
        language: str,
        voice: str | None = None,
        speed: float = 1.0,
    ) -> AudioChunk: ...


class MultilingualTTSRouter:
    """Route synthesis to Kokoro (Tier 1 + FR/IT/PT) or Piper (DE + zero-VRAM fallback) with caching."""

    def __init__(
        self,
        settings: Settings | None = None,
        kokoro: SingleShotTTS | None = None,
        piper: SingleShotTTS | None = None,
        cache: TTSDiskCache | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._kokoro: SingleShotTTS = kokoro or KokoroTTSProvider(self._settings)
        self._piper: SingleShotTTS = piper or PiperTTSProvider(self._settings)
        self._cache = cache or TTSDiskCache(self._settings.data_dir / "tts_cache")

    def _effective_voice(self, language: str, voice: str | None) -> str:
        return resolve_voice(language, voice)

    async def synthesize(
        self,
        text: str,
        *,
        language: str,
        voice: str | None = None,
        speed: float = 1.0,
    ) -> AudioChunk:
        """Synthesize a single chunk using disk cache, Kokoro primary, and Piper fallback."""
        lang = language.lower()
        cache_voice = self._effective_voice(lang, voice)
        primary_provider = "piper" if (lang == "de" or not KokoroTTSProvider.supports_language(lang)) else "kokoro"
        cached = self._cache.get(
            text=text,
            language=lang,
            voice=cache_voice,
            speed=speed,
            provider=primary_provider,
        )
        if cached is not None:
            return AudioChunk(
                wav_bytes=cached,
                sample_rate=24000,
                voice=cache_voice,
                provider=primary_provider,
                text=text,
                fallback=False,
                cache_hit=True,
            )

        chunk: AudioChunk
        if primary_provider == "piper":
            chunk = await self._piper.synthesize(text, language=lang, voice=cache_voice, speed=speed)
        else:
            try:
                chunk = await self._kokoro.synthesize(text, language=lang, voice=cache_voice, speed=speed)
            except Exception as exc:  # noqa: BLE001
                _logger.warning(
                    "tts_kokoro_fallback_to_piper",
                    language=lang,
                    voice=cache_voice,
                    error=str(exc),
                )
                fallback_chunk = await self._piper.synthesize(text, language=lang, voice=None, speed=speed)
                chunk = fallback_chunk.model_copy(update={"fallback": True})

        if not chunk.fallback:
            self._cache.put(
                text=text,
                language=lang,
                voice=cache_voice,
                speed=speed,
                provider=chunk.provider,
                wav_bytes=chunk.wav_bytes,
            )
        return chunk

    async def synthesize_stream(
        self,
        text: str,
        *,
        language: str,
        voice: str | None = None,
        speed: float = 1.0,
    ) -> AsyncIterator[AudioChunk]:
        """Yield synthesized AudioChunks sentence-by-sentence."""
        for sentence in split_sentences(text):
            yield await self.synthesize(sentence, language=language, voice=voice, speed=speed)
