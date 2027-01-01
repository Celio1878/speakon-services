"""PCM16 WAV encoding and resampling utilities."""

from __future__ import annotations

import io
import wave

import numpy as np

from app.tts.audio_dsp import normalize_and_trim_pcm, resample_pcm_bandlimited


def pcm_float_to_wav_bytes(samples: np.ndarray, sample_rate: int = 24000, *, normalize: bool = False) -> bytes:
    """Encode mono float32 samples in [-1.0, 1.0] into 16-bit PCM WAV bytes."""
    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    if normalize:
        mono = normalize_and_trim_pcm(mono, sample_rate=sample_rate)
    clipped = np.clip(mono, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def raw_pcm16_to_wav_bytes(pcm16_bytes: bytes, *, source_rate: int, target_rate: int = 24000) -> bytes:
    """Convert mono PCM16 bytes from source_rate to normalized target_rate WAV bytes."""
    arr = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if arr.size == 0:
        return pcm_float_to_wav_bytes(arr, sample_rate=target_rate)
    resampled = resample_pcm_bandlimited(arr, source_rate=source_rate, target_rate=target_rate)
    return pcm_float_to_wav_bytes(resampled, sample_rate=target_rate, normalize=True)
