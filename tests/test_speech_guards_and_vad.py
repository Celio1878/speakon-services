"""Unit tests for speech hygiene guards and adaptive VAD patience presets."""

from __future__ import annotations

from app.pipeline.speech_guards import (
    clean_whisper_transcript,
    is_echoed_tutor_reply,
    is_likely_self_echo,
    is_repetitive_tutor_reply,
    pick_varied_safe_fallback,
    sanitize_assistant_text,
)
from app.vad.patience import compute_effective_silence_ms, get_post_tts_cooldown_ms


def test_clean_whisper_transcript_strips_markers_and_hallucinations() -> None:
    assert clean_whisper_transcript("[BLANK_AUDIO] (music) ♪", duration_sec=1.0) == ""
    assert clean_whisper_transcript("Thanks for watching!", duration_sec=0.8) == ""
    assert clean_whisper_transcript("谢谢观看", duration_sec=1.0) == ""
    assert clean_whisper_transcript("Thanks for watching!", duration_sec=3.0) == "Thanks for watching!"
    assert clean_whisper_transcript("Hello (silence) there!", duration_sec=1.2) == "Hello there!"


def test_sanitize_assistant_text_strips_think_and_prefixes() -> None:
    raw = "<think>internal reasoning</think>\nTutor: Great job! Keep going."
    assert sanitize_assistant_text(raw) == "Great job! Keep going."
    assert sanitize_assistant_text("<|im_start|>Nice work<|im_end|>") == "Nice work"


def test_echo_and_repetition_guards() -> None:
    assert is_likely_self_echo("That sounds great tell me more", "That sounds great! Tell me more about it.", 800)
    assert not is_likely_self_echo("That sounds great tell me more", "That sounds great! Tell me more about it.", 4500)
    assert is_echoed_tutor_reply("I like drinking coffee", "I like drinking coffee!")
    assert not is_echoed_tutor_reply("I like drinking coffee", "Coffee is a great way to start the morning.")
    assert is_repetitive_tutor_reply("How was your weekend?", ["How was your weekend?"])
    assert not is_repetitive_tutor_reply("What did you cook tonight?", ["How was your weekend?"])


def test_pick_varied_safe_fallback_rotates_and_localizes() -> None:
    first = pick_varied_safe_fallback("pt")
    second = pick_varied_safe_fallback("pt", [first])
    assert first != second
    assert pick_varied_safe_fallback("zh") != pick_varied_safe_fallback("en")


def test_adaptive_vad_patience_thresholds() -> None:
    assert compute_effective_silence_ms("quick", 500) == 1300
    assert compute_effective_silence_ms("quick", 5000) == 900
    assert compute_effective_silence_ms("natural", 500) > compute_effective_silence_ms("natural", 5000)
    assert compute_effective_silence_ms("patient", 5000) == 2100
    assert get_post_tts_cooldown_ms("quick") == 450
    assert get_post_tts_cooldown_ms("natural") == 600
    assert get_post_tts_cooldown_ms("patient") == 750
