"""Reply-length presets, multilingual story/long-form intent detection, and token budgets."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

ReplyLengthPreset = Literal["short", "natural", "detailed"]
TurnBudgetMode = Literal["short", "natural", "detailed", "story"]

_STORY_INTENT_RE = re.compile(
    r"(?:\b(?:story|stories|tale|fable|anecdote|listening\s+practice|train(?:ing)?\s+listening)\b"
    r"|\b(?:hist[oó]ria|conto|treino\s+de\s+escuta|treinar\s+escuta|cu[eé]ntame|cuento)\b"
    r"|\b(?:raconte|histoire|storia|geschichte)\b|讲个故事|讲一个故事|故事|听力练习)",
    re.IGNORECASE,
)

_DETAILED_INTENT_RE = re.compile(
    r"(?:\b(?:in\s+detail|detailed|explain\s+thoroughly|longer\s+answer|long\s+answer|paragraph|monologue)\b"
    r"|\b(?:em\s+detalhes|detalhad[oa]|explique\s+melhor|resposta\s+longa|en\s+detalle|m[aá]s\s+largo)\b"
    r"|详细|展开说说)",
    re.IGNORECASE,
)

_FULL_TR = "Provide a natural translation of 'reply' in the learner's native language."


@dataclass(frozen=True, slots=True)
class TurnBudget:
    """Resolved prompt directives and Ollama token/context budgets for a single turn."""

    mode: TurnBudgetMode
    num_predict: int
    num_ctx: int
    length_directive: str
    translation_directive: str


def normalize_reply_length(raw: str | None) -> ReplyLengthPreset:
    """Normalize arbitrary user/client input into a supported ReplyLengthPreset."""
    cleaned = (raw or "").strip().lower()
    if cleaned in ("short", "detailed"):
        return cleaned  # type: ignore[return-value]
    return "natural"


def detect_longform_intent(user_text: str) -> Literal["story", "detailed", None]:
    """Detect whether the learner asked for a story/listening piece or detailed explanation."""
    text = user_text.strip()
    if not text:
        return None
    if _STORY_INTENT_RE.search(text):
        return "story"
    if _DETAILED_INTENT_RE.search(text):
        return "detailed"
    return None


def resolve_turn_budget(preset: str | None, user_text: str) -> TurnBudget:
    """Compute adaptive prompt directives and LLM token/context budgets for this turn."""
    normalized = normalize_reply_length(preset)
    intent = detect_longform_intent(user_text)

    if intent == "story":
        return TurnBudget(
            "story",
            1400,
            8192,
            "The learner wants a story for listening practice. Write an engaging, vivid, CEFR-appropriate "
            "story in 'reply' (~150-260 words) organized into 2-3 short paragraphs separated by blank lines "
            "(\\n\\n). End with 1-2 natural comprehension questions. Do NOT answer in one sentence.",
            "Keep 'translation' as a concise natural summary (2-4 sentences) of the story in the learner's "
            "native language so the JSON remains fast and complete.",
        )
    if normalized == "detailed" or intent == "detailed":
        return TurnBudget(
            "detailed",
            1150,
            8192,
            "Write a rich, expressive 'reply' of 1-2 short paragraphs (~110-180 words) separated by a blank "
            "line (\\n\\n) when helpful. Include concrete details, examples, or a short relatable anecdote, "
            "and close with an open-ended question.",
            _FULL_TR,
        )
    if normalized == "short":
        return TurnBudget("short", 450, 6144, "Keep 'reply' crisp: 2-3 natural sentences (~25-50 words).", _FULL_TR)
    return TurnBudget(
        "natural",
        800,
        8192,
        "Write a warm, flowing 'reply' of 3-5 natural sentences (~60-110 words) that genuinely develops "
        "the conversation with relatable details, curiosity, and a thoughtful follow-up question.",
        _FULL_TR,
    )
