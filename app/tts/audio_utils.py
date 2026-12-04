"""PCM16 WAV encoding and resampling utilities."""

from __future__ import annotations

import io
import wave

import numpy as np


def pcm_float_to_wav_bytes(samples: np.ndarray, sample_rate: int = 24000) -> bytes:
    """Encode mono float32 samples in [-1.0, 1.0] into 16-bit PCM WAV bytes."""
    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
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
    if arr.size == 0 or source_rate == target_rate:
        return pcm_float_to_wav_bytes(arr, sample_rate=target_rate)

    out_len = max(1, int(round(arr.size * target_rate / source_rate)))
    x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
    resampled = np.interp(x_new, x_old, arr).astype(np.float32)
    return pcm_float_to_wav_bytes(resampled, sample_rate=target_rate)
