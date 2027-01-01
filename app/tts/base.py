"""Text-to-Speech protocol and typed AudioChunk model."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

from pydantic import BaseModel


class AudioChunk(BaseModel):
    """Single synthesized WAV audio chunk."""

    wav_bytes: bytes
    sample_rate: int = 24000
    voice: str
    provider: str
    text: str
    fallback: bool = False
    cache_hit: bool = False


class TTSProvider(Protocol):
    """Interface for Text-to-Speech providers."""

    async def synthesize(
        self,
        text: str,
        *,
        language: str,
        voice: str | None = None,
        speed: float = 1.0,
    ) -> AudioChunk:
        """Synthesize text into a single WAV AudioChunk."""
        ...

    def synthesize_stream(
        self,
        text: str,
        *,
        language: str,
        voice: str | None = None,
        speed: float = 1.0,
    ) -> AsyncIterator[AudioChunk]:
        """Yield WAV AudioChunks sentence-by-sentence."""
        ...
