"""Pure PCM audio DSP utilities: band-limited resampling, silence trim, normalization, and fades."""

from __future__ import annotations

import numpy as np


def resample_pcm_bandlimited(
    samples: np.ndarray,
    *,
    source_rate: int,
    target_rate: int = 24000,
) -> np.ndarray:
    """Resample mono float32 PCM using PyAV band-limited polyphase resampler with np.interp fallback."""
    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    if mono.size == 0 or source_rate == target_rate:
        return mono

    try:
        import av

        frame = av.AudioFrame.from_ndarray(mono.reshape(1, -1), format="flt", layout="mono")
        frame.sample_rate = source_rate
        resampler = av.AudioResampler(format="flt", layout="mono", rate=target_rate)
        chunks: list[np.ndarray] = []
        for out_frame in resampler.resample(frame):
            chunks.append(out_frame.to_ndarray().reshape(-1).astype(np.float32, copy=False))
        for flushed in resampler.resample(None):
            chunks.append(flushed.to_ndarray().reshape(-1).astype(np.float32, copy=False))
        if chunks:
            return np.concatenate(chunks, axis=0)
    except Exception:  # noqa: BLE001
        pass

    out_len = max(1, int(round(mono.size * target_rate / source_rate)))
    x_old = np.linspace(0.0, 1.0, num=mono.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
    return np.interp(x_new, x_old, mono).astype(np.float32)


def normalize_and_trim_pcm(
    samples: np.ndarray,
    *,
    sample_rate: int = 24000,
    target_peak: float = 0.88,
    fade_ms: float = 8.0,
    silence_threshold: float = 0.004,
) -> np.ndarray:
    """Trim dead leading/trailing silence (keeping ~25 ms pad), peak-normalize, and apply cosine fades."""
    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        return mono

    active = np.flatnonzero(np.abs(mono) >= silence_threshold)
    if active.size > 0:
        pad = int(round(sample_rate * 0.025))
        start = max(0, int(active[0]) - pad)
        end = min(mono.size, int(active[-1]) + pad + 1)
        out = mono[start:end].copy()
    else:
        return mono

    peak = float(np.max(np.abs(out)))
    if peak >= 0.01:
        gain = min(target_peak / peak, 3.0)
        out *= gain

    fade_samples = min(int(round(sample_rate * (fade_ms / 1000.0))), out.size // 4)
    if fade_samples > 1:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, num=fade_samples, dtype=np.float32))
        out[:fade_samples] *= ramp
        out[-fade_samples:] *= ramp[::-1]

    return np.clip(out, -1.0, 1.0)
