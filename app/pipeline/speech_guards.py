"""Pure speech hygiene, echo detection, anti-repetition, and localized fallback guards."""

from __future__ import annotations

import re
import unicodedata

from app.pipeline.speech_fallbacks import SAFE_FALLBACKS, SHORT_HALLUCINATIONS

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_PUNCT_ONLY_RE = re.compile(r"^[\W_\s]+$", re.UNICODE)
_NON_SPEECH_RE = re.compile(
    r"\((?:music|applause|laughter|silence|inaudible|background noise|blank audio|singing)[^)]*\)",
    re.I,
)
_THINK_RE = re.compile(r"<think>[\s\S]*?(?:</think>|$)", re.I)
_CTRL_TOKEN_RE = re.compile(r"<\|(?:im_start|im_end|endoftext|eot_id)\|>", re.I)
_SPEAKER_PREFIX_RE = re.compile(r"^(?:SpeakOn|Tutor|Assistant|AI)\s*[:：\-]\s*", re.I)


def normalize_for_comparison(text: str) -> str:
    """Normalize text via NFKC, lowercase, and punctuation stripping."""
    cleaned = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"[^\w\s]", " ", cleaned).strip()


def _tokens(norm: str) -> list[str]:
    if not norm:
        return []
    if _CJK_RE.search(norm):
        compact = re.sub(r"\s+", "", norm)
        return [compact[i : i + 2] for i in range(len(compact) - 1)] if len(compact) > 1 else list(compact)
    return [tok for tok in norm.split() if tok]


def _overlap(a: str, b: str) -> float:
    ta, tb = _tokens(normalize_for_comparison(a)), set(_tokens(normalize_for_comparison(b)))
    return (sum(1 for tok in ta if tok in tb) / max(1, min(len(ta), len(tb)))) if (ta and tb) else 0.0


def clean_whisper_transcript(raw: str, duration_sec: float = 0.0) -> str:
    """Strip bracketed Whisper markers, non-speech notes, and short-clip silence hallucinations."""
    stripped = _NON_SPEECH_RE.sub(" ", re.sub(r"\[[^\]]*\]", " ", raw)).replace("♪", " ")
    stripped = re.sub(r"\s+", " ", stripped).strip()
    if not stripped or _PUNCT_ONLY_RE.match(stripped):
        return ""
    if 0.0 < duration_sec < 1.5 and normalize_for_comparison(stripped) in SHORT_HALLUCINATIONS:
        return ""
    return stripped


def sanitize_assistant_text(raw: str) -> str:
    """Strip reasoning tags, control tokens, markdown fences, and speaker prefixes from tutor text."""
    cleaned = _CTRL_TOKEN_RE.sub("", _THINK_RE.sub("", raw)).strip()
    cleaned = re.sub(r"^```(?:json|text)?\s*|\s*```$", "", cleaned, flags=re.I).strip()
    cleaned = _SPEAKER_PREFIX_RE.sub("", cleaned).strip()
    return re.sub(r"[ \t]{2,}", " ", cleaned)


def is_likely_self_echo(transcript: str, last_tutor_reply: str, ms_since_tts_ended: float) -> bool:
    """Detect acoustic self-echo of the tutor's just-spoken reply within a 3 s window."""
    if not transcript.strip() or not last_tutor_reply.strip() or not (0.0 <= ms_since_tts_ended <= 3000.0):
        return False
    tn, rn = normalize_for_comparison(transcript), normalize_for_comparison(last_tutor_reply)
    if not tn or not rn:
        return False
    if _CJK_RE.search(tn):
        if len(re.sub(r"\s+", "", tn)) < 6:
            return False
    elif len(tn.split()) < 3:
        return False
    return tn == rn or tn in rn or _overlap(tn, rn) >= 0.72


def is_echoed_tutor_reply(user_text: str, reply_text: str) -> bool:
    """Detect when an LLM parroted the learner's utterance verbatim or near-verbatim."""
    un, rn = normalize_for_comparison(user_text), normalize_for_comparison(reply_text)
    if not un or not rn:
        return False
    if un == rn:
        return True
    tu, tr = set(_tokens(un)), set(_tokens(rn))
    return bool(tu and tr and len(tu & tr) / len(tu | tr) >= 0.85)


def is_repetitive_tutor_reply(candidate: str, recent_replies: list[str]) -> bool:
    """Detect when a candidate tutor reply closely repeats a recent tutor message (Jaccard-based)."""
    cand_norm = normalize_for_comparison(candidate)
    if not cand_norm or not recent_replies:
        return False
    cand_tokens = _tokens(cand_norm)
    cand_set = set(cand_tokens)
    for prev in recent_replies[-4:]:
        prev_norm = normalize_for_comparison(prev)
        if not prev_norm:
            continue
        if cand_norm == prev_norm:
            return True
        prev_tokens = _tokens(prev_norm)
        if not cand_tokens or not prev_tokens:
            continue
        # Never discard a long story/explanation just because it shares words with a short earlier reply.
        if len(cand_tokens) >= 2.2 * len(prev_tokens) or len(prev_tokens) >= 2.2 * len(cand_tokens):
            continue
        prev_set = set(prev_tokens)
        if (len(cand_set & prev_set) / max(1, len(cand_set | prev_set))) >= 0.72:
            return True
    return False


def pick_varied_safe_fallback(language: str, recent_replies: list[str] | None = None) -> str:
    """Return a localized natural fallback reply not seen in recent turns."""
    options = SAFE_FALLBACKS.get(language.lower(), SAFE_FALLBACKS["en"])
    seen = {normalize_for_comparison(r) for r in (recent_replies or [])}
    fallback = options[len(seen) % len(options)]
    return next((opt for opt in options if normalize_for_comparison(opt) not in seen), fallback)
