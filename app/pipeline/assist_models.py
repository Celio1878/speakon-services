"""Pydantic schemas for on-demand coaching assists (hint & simplify)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class AssistHint(BaseModel):
    """Single contextual reply suggestion for the learner."""

    text: str
    translation: str = ""
    pinyin: str | None = None


class AssistRequest(BaseModel):
    """Request payload for on-demand coaching assist."""

    mode: Literal["hint", "simplify"]
    model: str | None = None


class AssistResponse(BaseModel):
    """Result of hint generation or last-reply simplification."""

    mode: Literal["hint", "simplify"]
    hints: list[AssistHint] = Field(default_factory=list)
    simplified_reply: str | None = None
    translation: str | None = None
    pinyin: str | None = None


class HintDraft(BaseModel):
    """Structured LLM draft for reply hints."""

    hints: list[AssistHint] = Field(default_factory=list)


class SimplifyDraft(BaseModel):
    """Structured LLM draft for simplified tutor reply."""

    simplified_reply: str
    translation: str = ""
    pinyin: str | None = None
