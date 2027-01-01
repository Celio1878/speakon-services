"""Multi-voice TTS catalog lookup helpers (0 extra VRAM for Kokoro-82M voices)."""

from __future__ import annotations

from app.tts.voice_catalog_data import VOICE_CATALOG, VOICE_PREVIEW_SAMPLES, VoiceOption

__all__ = [
    "VOICE_CATALOG",
    "VOICE_PREVIEW_SAMPLES",
    "VoiceOption",
    "kokoro_lang_code_for_voice",
    "list_voices",
    "resolve_voice",
]

_KOKORO_DEFAULT_CODE: dict[str, str] = {
    "en": "a",
    "es": "e",
    "zh": "z",
    "fr": "f",
    "it": "i",
    "pt": "p",
}


def list_voices(language: str | None = None) -> list[VoiceOption]:
    """Return curated voice options, optionally filtered by ISO language code."""
    if not language:
        return list(VOICE_CATALOG)
    lang = language.lower()
    return [v for v in VOICE_CATALOG if v.language == lang]


def resolve_voice(language: str, requested_voice: str | None = None) -> str:
    """Resolve a requested voice ID against the catalog, falling back to the language default."""
    lang = language.lower()
    candidates = list_voices(lang)
    if requested_voice:
        for opt in candidates:
            if opt.id == requested_voice:
                return opt.id
    for opt in candidates:
        if opt.default:
            return opt.id
    return candidates[0].id if candidates else "af_heart"


def kokoro_lang_code_for_voice(language: str, voice: str) -> str:
    """Map language + voice ID to Kokoro pipeline lang_code (supports UK 'b' voices)."""
    lang = language.lower()
    if lang == "en" and voice.startswith(("bf_", "bm_")):
        return "b"
    return _KOKORO_DEFAULT_CODE.get(lang, "a")
