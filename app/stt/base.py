"""Speech-to-Text provider protocol and typed transcript models."""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel, Field

STTModelSize = Literal["small", "medium"]


class WordTiming(BaseModel):
    """Word-level timestamp and confidence probability from STT."""

    text: str
    start: float
    end: float
    probability: float = Field(ge=0.0, le=1.0)


class Transcript(BaseModel):
    """Structured speech transcription result."""

    text: str
    language: str
    language_probability: float = Field(ge=0.0, le=1.0, default=1.0)
    duration_sec: float = Field(ge=0.0, default=0.0)
    words: list[WordTiming] = Field(default_factory=list)


class STTProvider(Protocol):
    """Interface for Speech-to-Text providers."""

    async def transcribe(
        self,
        audio_bytes: bytes,
        *,
        language_hint: str | None = None,
        model_size: STTModelSize = "small",
    ) -> Transcript:
        """Transcribe encoded audio bytes into a Transcript with word timings."""
        ...
