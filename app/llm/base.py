"""LLM provider protocol and validated structured tutor response schemas."""

from __future__ import annotations

from typing import Literal, Protocol, TypeVar

from pydantic import BaseModel, Field

TModel = TypeVar("TModel", bound=BaseModel)


class TutorCorrection(BaseModel):
    """Single inline grammar or phrasing suggestion for the learner."""

    original: str
    corrected: str
    explanation: str
    category: str = "grammar"


class PronunciationFeedback(BaseModel):
    """Optional pronunciation guidance synthesized by the tutor."""

    summary: str
    focus_words: list[str] = Field(default_factory=list)


class TutorReply(BaseModel):
    """Validated JSON structure returned by the language tutor LLM."""

    reply: str
    translation: str = ""
    pinyin: str | None = None
    hanzi: str | None = None
    corrections: list[TutorCorrection] = Field(default_factory=list)
    pronunciation_feedback: PronunciationFeedback | None = None
    suggested_followups: list[str] = Field(default_factory=list)


class ModelInfo(BaseModel):
    """Locally available Ollama model descriptor."""

    name: str
    role: str | None = None
    size_bytes: int | None = None
    available: bool = True


class ChatMessage(BaseModel):
    """OpenAI/Ollama compatible chat message."""

    role: Literal["system", "user", "assistant"]
    content: str


class LLMProvider(Protocol):
    """Interface for local or mocked LLM providers."""

    async def list_models(self) -> list[ModelInfo]:
        """Discover locally available models without triggering pulls."""
        ...

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        model: str | None = None,
        target_language: str = "en",
        think: bool = False,
        num_predict: int = 800,
        num_ctx: int = 8192,
    ) -> TutorReply:
        """Generate a validated structured TutorReply."""
        ...

    async def chat_json(
        self,
        messages: list[ChatMessage],
        response_model: type[TModel],
        *,
        model: str | None = None,
        think: bool = False,
        num_predict: int = 700,
    ) -> TModel:
        """Generate a validated structured Pydantic response for JSON engines."""
        ...
