"""faster-whisper STT adapter with PyAV decoding and CUDA int8_float16 support."""

from __future__ import annotations

import asyncio
import io
from typing import Any

import numpy as np

from app.core.config import Settings, get_settings
from app.core.cuda import configure_ai_runtime
from app.core.resilience import CircuitBreaker, run_with_resilience
from app.stt.base import STTModelSize, Transcript, WordTiming

MODEL_REPOS: dict[STTModelSize, str] = {
    "small": "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium",
}


def decode_audio_to_16k_mono(audio_bytes: bytes) -> np.ndarray:
    """Decode encoded audio bytes (WAV/WebM/M4A/Opus/MP3) to 16 kHz mono float32 PCM."""
    if not audio_bytes:
        raise ValueError("Audio payload is empty")

    import av

    resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
    chunks: list[np.ndarray] = []

    with av.open(io.BytesIO(audio_bytes), mode="r") as container:
        if not hasattr(container, "decode"):
            raise ValueError("Opened container cannot decode audio")
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError("No audio stream found in payload")
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                chunks.append(arr.reshape(-1).astype(np.float32, copy=False))
        for flushed in resampler.resample(None):
            arr = flushed.to_ndarray()
            chunks.append(arr.reshape(-1).astype(np.float32, copy=False))

    if not chunks:
        raise ValueError("Decoded audio contains zero samples")
    return np.concatenate(chunks, axis=0)


def _get_free_vram_mb() -> float | None:
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return float(mem.free) / (1024**2)
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001
        return None


def _is_cuda_memory_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "cuda" in msg and ("out of memory" in msg or "alloc" in msg or "failed with error" in msg)


class FasterWhisperSTTProvider:
    """Local GPU/CPU STT backed by faster-whisper (CTranslate2)."""

    def __init__(self, settings: Settings | None = None, timeout_sec: float = 30.0) -> None:
        self._settings = settings or get_settings()
        self._timeout_sec = timeout_sec
        self._breaker = CircuitBreaker("stt:faster-whisper")
        self._models: dict[tuple[STTModelSize, str, str], Any] = {}

    def _select_device_and_compute(self, *, force_cpu: bool = False) -> tuple[str, str]:
        if force_cpu:
            return "cpu", "int8"
        configure_ai_runtime(self._settings)
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            free_mb = _get_free_vram_mb()
            if free_mb is not None and free_mb < 900.0:
                return "cpu", "int8"
            return "cuda", "int8_float16"
        return "cpu", "int8"

    def _get_model(self, model_size: STTModelSize, *, force_cpu: bool = False) -> Any:
        device, compute_type = self._select_device_and_compute(force_cpu=force_cpu)
        cache_key = (model_size, device, compute_type)
        if cache_key not in self._models:
            from faster_whisper import WhisperModel

            self._models[cache_key] = WhisperModel(
                MODEL_REPOS[model_size],
                device=device,
                compute_type=compute_type,
                download_root=str(self._settings.hf_home / "hub"),
            )
        return self._models[cache_key]

    def preload(self, model_size: STTModelSize = "small") -> None:
        """Warm up the requested Whisper model into memory."""
        self._get_model(model_size)

    def _transcribe_sync(
        self,
        audio_bytes: bytes,
        language_hint: str | None,
        model_size: STTModelSize,
        *,
        force_cpu: bool = False,
    ) -> Transcript:
        audio = decode_audio_to_16k_mono(audio_bytes)
        effective_size: STTModelSize = model_size
        if not force_cpu and model_size == "medium":
            free_mb = _get_free_vram_mb()
            if free_mb is not None and free_mb < 2000.0:
                effective_size = "small"
        use_vad = len(audio) >= 16000
        try:
            model = self._get_model(effective_size, force_cpu=force_cpu)
            transcribe_kwargs: dict[str, Any] = {
                "language": language_hint,
                "beam_size": 2,
                "word_timestamps": True,
                "condition_on_previous_text": False,
                "vad_filter": use_vad,
            }
            if use_vad:
                transcribe_kwargs["vad_parameters"] = {"min_silence_duration_ms": 500}
            segments_iter, info = model.transcribe(audio, **transcribe_kwargs)
            segments = list(segments_iter)
        except RuntimeError as exc:
            if not force_cpu and _is_cuda_memory_error(exc):
                self._models.pop((effective_size, "cuda", "int8_float16"), None)
                return self._transcribe_sync(audio_bytes, language_hint, "small", force_cpu=True)
            raise
        texts: list[str] = []
        words: list[WordTiming] = []
        for seg in segments:
            if seg.text:
                texts.append(seg.text.strip())
            for word in getattr(seg, "words", None) or ():
                prob = float(getattr(word, "probability", 1.0))
                clamped = max(0.0, min(1.0, prob))
                words.append(
                    WordTiming(
                        text=str(word.word).strip(),
                        start=float(word.start),
                        end=float(word.end),
                        probability=clamped,
                    )
                )

        joined = " ".join(part for part in texts if part).strip()
        lang = str(getattr(info, "language", language_hint or "en"))
        lang_prob = max(0.0, min(1.0, float(getattr(info, "language_probability", 1.0))))
        duration = float(getattr(info, "duration", len(audio) / 16000.0))
        return Transcript(
            text=joined,
            language=lang,
            language_probability=lang_prob,
            duration_sec=max(0.0, duration),
            words=words,
        )

    async def transcribe(
        self,
        audio_bytes: bytes,
        *,
        language_hint: str | None = None,
        model_size: STTModelSize = "small",
    ) -> Transcript:
        """Decode audio and transcribe via faster-whisper with timeout and circuit breaker."""

        async def _op() -> Transcript:
            return await asyncio.to_thread(self._transcribe_sync, audio_bytes, language_hint, model_size)

        return await run_with_resilience(_op, breaker=self._breaker, timeout_sec=self._timeout_sec, max_attempts=1)
