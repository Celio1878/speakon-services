"""Sentence-level chunking supporting both Latin and CJK punctuation."""

from __future__ import annotations

import re

_SPLIT_RE = re.compile(r"(?<=[.!?。！？；\n])\s*")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _join_chunks(left: str, right: str) -> str:
    if not left:
        return right
    if _CJK_RE.search(left[-1]) or left[-1] in "。！？；":
        return f"{left}{right}"
    return f"{left} {right}"


def split_sentences(text: str, *, min_chars: int = 16) -> list[str]:
    """Split text into natural speakable sentence chunks without tiny trailing fragments."""
    cleaned = text.strip()
    if not cleaned:
        return []

    raw_parts = [part.strip() for part in _SPLIT_RE.split(cleaned) if part.strip()]
    if len(raw_parts) <= 1:
        return raw_parts

    merged: list[str] = []
    buffer = ""
    for part in raw_parts:
        buffer = _join_chunks(buffer, part)
        threshold = 6 if _CJK_RE.search(buffer) else min_chars
        if len(buffer) >= threshold:
            merged.append(buffer)
            buffer = ""
    if buffer:
        if merged:
            merged[-1] = _join_chunks(merged[-1], buffer)
        else:
            merged.append(buffer)
    return merged
