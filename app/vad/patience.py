"""Adaptive VAD patience presets for Hands-Free turn detection."""

from __future__ import annotations

from typing import Literal

VadPatiencePreset = Literal["quick", "natural", "patient"]

VAD_PATIENCE_PRESETS: dict[VadPatiencePreset, dict[str, int]] = {
    "quick": {"base_silence_ms": 900, "short_fragment_silence_ms": 1300, "cooldown_ms": 450},
    "natural": {"base_silence_ms": 1350, "short_fragment_silence_ms": 1900, "cooldown_ms": 600},
    "patient": {"base_silence_ms": 2100, "short_fragment_silence_ms": 2600, "cooldown_ms": 750},
}


def normalize_patience_preset(preset: str | None) -> VadPatiencePreset:
    """Return a valid patience preset name, defaulting to 'natural'."""
    if preset in VAD_PATIENCE_PRESETS:
        return preset
    return "natural"


def compute_effective_silence_ms(preset: str | None, spoken_duration_ms: float) -> int:
    """Compute adaptive silence commit threshold based on preset and utterance length."""
    cfg = VAD_PATIENCE_PRESETS[normalize_patience_preset(preset)]
    duration = max(0.0, spoken_duration_ms)
    base = cfg["base_silence_ms"]
    short = cfg["short_fragment_silence_ms"]
    if duration < 1800.0:
        return short
    if duration < 4500.0:
        ratio = (duration - 1800.0) / (4500.0 - 1800.0)
        return int(round(short + (base - short) * ratio))
    return base


def get_post_tts_cooldown_ms(preset: str | None) -> int:
    """Return recommended echo-safe post-TTS mic cooldown in milliseconds."""
    return VAD_PATIENCE_PRESETS[normalize_patience_preset(preset)]["cooldown_ms"]
