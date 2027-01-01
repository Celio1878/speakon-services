"""Kokoro-82M GPU TTS provider for Tier 1 (EN/ES/ZH) and FR/IT/PT."""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np

from app.core.config import Settings, get_settings
from app.core.cuda import configure_ai_runtime
from app.core.resilience import CircuitBreaker, run_with_resilience
from app.tts.audio_utils import pcm_float_to_wav_bytes
from app.tts.base import AudioChunk
from app.tts.voice_catalog import kokoro_lang_code_for_voice, resolve_voice

KOKORO_LANG_MAP: dict[str, tuple[str, str]] = {
    "en": ("a", "af_heart"),
    "es": ("e", "ef_dora"),
    "zh": ("z", "zf_xiaobei"),
    "fr": ("f", "ff_siwis"),
    "it": ("i", "if_sara"),
    "pt": ("p", "pf_dora"),
}


class KokoroTTSProvider:
    """Multilingual neural TTS backed by hexgrad/Kokoro-82M."""

    def __init__(self, settings: Settings | None = None, timeout_sec: float = 20.0) -> None:
        self._settings = settings or get_settings()
        self._timeout_sec = timeout_sec
        self._breaker = CircuitBreaker("tts:kokoro")
        self._pipelines: dict[str, Any] = {}
        self._shared_model: Any | None = None

    @staticmethod
    def supports_language(language: str) -> bool:
        """Return True if Kokoro has a supported pipeline for language."""
        return language.lower() in KOKORO_LANG_MAP

    @staticmethod
    def default_voice(language: str) -> str:
        """Return the configured default Kokoro voice ID for language."""
        entry = KOKORO_LANG_MAP.get(language.lower())
        return entry[1] if entry else "af_heart"

    def _get_pipeline(self, lang_code: str) -> Any:
        if lang_code not in self._pipelines:
            configure_ai_runtime(self._settings)
            import torch
            from kokoro import KPipeline

            device = "cuda" if torch.cuda.is_available() else "cpu"
            model_arg = self._shared_model if self._shared_model is not None else True
            pipeline = KPipeline(
                lang_code=lang_code,
                repo_id="hexgrad/Kokoro-82M",
                model=model_arg,
                device=device,
            )
            if self._shared_model is None:
                self._shared_model = pipeline.model
            self._pipelines[lang_code] = pipeline
        return self._pipelines[lang_code]

    def preload(self, language: str = "en") -> None:
        """Pre-initialize a language pipeline into memory."""
        lang_code, _ = KOKORO_LANG_MAP[language.lower()]
        self._get_pipeline(lang_code)

    def _synthesize_sync(self, text: str, language: str, voice: str | None, speed: float) -> AudioChunk:
        lang = language.lower()
        if lang not in KOKORO_LANG_MAP:
            raise ValueError(f"Kokoro does not support language: {language}")
        chosen_voice = resolve_voice(lang, voice)
        lang_code = kokoro_lang_code_for_voice(lang, chosen_voice)
        pipeline = self._get_pipeline(lang_code)

        segments: list[np.ndarray] = []
        for _, _, audio in pipeline(text, voice=chosen_voice, speed=speed):
            if audio is None:
                continue
            arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
            segments.append(arr.reshape(-1).astype(np.float32, copy=False))

        if not segments:
            raise RuntimeError(f"Kokoro returned empty audio for text: {text[:40]}")
        combined = np.concatenate(segments, axis=0)
        wav_bytes = pcm_float_to_wav_bytes(combined, sample_rate=24000, normalize=True)
        return AudioChunk(wav_bytes=wav_bytes, sample_rate=24000, voice=chosen_voice, provider="kokoro", text=text)

    async def synthesize(
        self,
        text: str,
        *,
        language: str,
        voice: str | None = None,
        speed: float = 1.0,
    ) -> AudioChunk:
        """Synthesize text via Kokoro with timeout and circuit breaker."""

        async def _op() -> AudioChunk:
            return await asyncio.to_thread(self._synthesize_sync, text, language, voice, speed)

        return await run_with_resilience(_op, breaker=self._breaker, timeout_sec=self._timeout_sec, max_attempts=1)
