"""Deterministic Mandarin tone-marked Pinyin enrichment and validation."""

from __future__ import annotations

import re

from pypinyin import Style, lazy_pinyin

from app.llm.base import TutorReply

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_TONE_MARK_RE = re.compile(r"[āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ]")
_NUMERIC_TONE_RE = re.compile(r"[a-zA-Züv]+[1-5]\b")


def contains_cjk(text: str) -> bool:
    """Return True if text contains at least one CJK unified ideograph."""
    return bool(_CJK_RE.search(text))


def count_cjk(text: str) -> int:
    """Return the count of CJK unified ideographs in text."""
    return len(_CJK_RE.findall(text))


def to_tone_marked_pinyin(hanzi: str) -> str:
    """Generate clean space-separated tone-marked Pinyin from Simplified/Traditional Hanzi."""
    tokens = lazy_pinyin(hanzi.strip(), style=Style.TONE, errors="default")
    joined = " ".join(tok.strip() for tok in tokens if tok.strip())
    # Remove spaces before common CJK/ASCII punctuation for clean display.
    return re.sub(r"\s+([，。！？；：,.!?;:])", r"\1", joined)


def is_valid_tone_pinyin(pinyin_str: str | None, hanzi: str) -> bool:
    """Validate that pinyin_str contains tone-marked syllables proportional to CJK characters."""
    if not pinyin_str or not pinyin_str.strip():
        return False
    if _NUMERIC_TONE_RE.search(pinyin_str):
        return False
    cjk_len = count_cjk(hanzi)
    if cjk_len == 0:
        return True
    has_tone_or_neutral = bool(_TONE_MARK_RE.search(pinyin_str)) or bool(re.search(r"[a-zA-Z]+", pinyin_str))
    if not has_tone_or_neutral:
        return False
    # Each CJK char yields ~1 syllable; reject severely truncated LLM pinyin strings.
    alpha_tokens = re.findall(r"[a-zA-Zāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜü]+", pinyin_str)
    if len(alpha_tokens) < max(1, int(cjk_len * 0.4)):
        return False
    return True


def enrich_mandarin_reply(reply: TutorReply) -> TutorReply:
    """Guarantee Mandarin turns carry both Hanzi and valid tone-marked Pinyin."""
    hanzi = (reply.hanzi or reply.reply).strip()
    if not contains_cjk(hanzi) and contains_cjk(reply.reply):
        hanzi = reply.reply.strip()

    pinyin_val = reply.pinyin.strip() if reply.pinyin else None
    if contains_cjk(hanzi) and not is_valid_tone_pinyin(pinyin_val, hanzi):
        pinyin_val = to_tone_marked_pinyin(hanzi)

    return reply.model_copy(update={"hanzi": hanzi, "pinyin": pinyin_val})
