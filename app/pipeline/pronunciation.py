"""Word-confidence pronunciation proxy scoring and repeat-after-me accuracy helper.

NOTE: Scores are derived from STT word-level confidence probabilities and normalized
transcript similarity; they act as a fast local practice proxy rather than phoneme-level GOP.
"""

from __future__ import annotations

import re
import unicodedata

from pydantic import BaseModel, Field

from app.stt.base import Transcript


class PronunciationWord(BaseModel):
    """Per-word timing and confidence breakdown."""

    text: str
    start: float
    end: float
    probability: float
    flagged: bool


class PronunciationResult(BaseModel):
    """Turn-level pronunciation proxy summary."""

    overall_score: float = Field(ge=0.0, le=100.0)
    flagged_words: list[str] = Field(default_factory=list)
    words: list[PronunciationWord] = Field(default_factory=list)


def compute_pronunciation_score(transcript: Transcript, *, low_conf_threshold: float = 0.6) -> PronunciationResult:
    """Compute overall 0-100 confidence score and flag low-probability words."""
    if not transcript.words:
        score = 100.0 if transcript.text.strip() else 0.0
        return PronunciationResult(overall_score=score, flagged_words=[], words=[])

    words: list[PronunciationWord] = []
    flagged: list[str] = []
    probs: list[float] = []
    for item in transcript.words:
        prob = max(0.0, min(1.0, float(item.probability)))
        is_flagged = prob < low_conf_threshold
        probs.append(prob)
        words.append(
            PronunciationWord(
                text=item.text,
                start=item.start,
                end=item.end,
                probability=round(prob, 4),
                flagged=is_flagged,
            )
        )
        if is_flagged and item.text:
            flagged.append(item.text)

    overall = round((sum(probs) / len(probs)) * 100.0, 1)
    return PronunciationResult(overall_score=overall, flagged_words=flagged, words=words)


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"[^\w\s]", "", decomposed).strip()


def score_repeat_after_me(reference: str, hypothesis: str) -> float:
    """Compute 0-100 normalized Levenshtein similarity for repeat-after-me drills."""
    ref_norm = _normalize(reference)
    hyp_norm = _normalize(hypothesis)
    if not ref_norm and not hyp_norm:
        return 100.0
    if not ref_norm or not hyp_norm:
        return 0.0

    n, m = len(ref_norm), len(hyp_norm)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            if ref_norm[i - 1] == hyp_norm[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    dist = dp[m]
    return round(max(0.0, (1.0 - dist / max(n, m)) * 100.0), 1)
