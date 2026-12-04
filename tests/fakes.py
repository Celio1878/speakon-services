"""Deterministic in-memory fake AI providers for CPU-only CI testing."""

from __future__ import annotations

from collections.abc import AsyncIterator

import numpy as np

from app.llm.base import ChatMessage, ModelInfo, TutorReply
from app.llm.pinyin import enrich_mandarin_reply
from app.stt.base import STTModelSize, Transcript, WordTiming
from app.tts.audio_utils import pcm_float_to_wav_bytes
from app.tts.base import AudioChunk
from app.tts.chunker import split_sentences
from app.vad.base import VADEvent


class FakeSTTProvider:
    """In-memory STT fake returning predictable word timings."""

    def __init__(self, text: str = "Hello world", language: str = "en") -> None:
        self.text = text
        self.language = language

    async def transcribe(
        self,
        audio_bytes: bytes,
        *,
        language_hint: str | None = None,
        model_size: STTModelSize = "small",
    ) -> Transcript:
        lang = language_hint or self.language
        words = [
            WordTiming(text=tok, start=idx * 0.3, end=(idx + 1) * 0.3, probability=0.95)
            for idx, tok in enumerate(self.text.split())
        ]
        return Transcript(
            text=self.text,
            language=lang,
            language_probability=0.99,
            duration_sec=max(0.5, len(words) * 0.3),
            words=words,
        )


class FakeLLMProvider:
    """In-memory LLM fake returning structured TutorReply payloads."""

    def __init__(self, models: list[ModelInfo] | None = None) -> None:
        self._models = models or [
            ModelInfo(name="qwen3.5-fast:9b", role="fast", size_bytes=6_600_000_000, available=True),
            ModelInfo(name="qwen3.5:9b", role="deep", size_bytes=6_600_000_000, available=True),
            ModelInfo(name="llama3.1:latest", role="alt", size_bytes=4_900_000_000, available=True),
        ]

    async def list_models(self) -> list[ModelInfo]:
        return list(self._models)

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        model: str | None = None,
        target_language: str = "en",
        think: bool = False,
    ) -> TutorReply:
        if target_language.lower() == "zh":
            reply = TutorReply(reply="你好！今天怎么样？", translation="Olá! Como você está hoje?")
            return enrich_mandarin_reply(reply)
        return TutorReply(
            reply="That sounds great! Tell me more about your day.",
            translation="Isso parece ótimo! Me conte mais sobre o seu dia.",
        )


class FakeTTSProvider:
    """In-memory TTS fake producing valid 24 kHz WAV silence chunks."""

    def __init__(self, provider_name: str = "fake", fail: bool = False) -> None:
        self.provider_name = provider_name
        self.fail = fail
        self.calls: list[str] = []

    async def synthesize(
        self,
        text: str,
        *,
        language: str,
        voice: str | None = None,
        speed: float = 1.0,
    ) -> AudioChunk:
        if self.fail:
            raise RuntimeError(f"{self.provider_name} forced failure")
        self.calls.append(text)
        samples = np.zeros(2400, dtype=np.float32)
        return AudioChunk(
            wav_bytes=pcm_float_to_wav_bytes(samples, sample_rate=24000),
            sample_rate=24000,
            voice=voice or "fake_voice",
            provider=self.provider_name,
            text=text,
        )

    async def synthesize_stream(
        self,
        text: str,
        *,
        language: str,
        voice: str | None = None,
        speed: float = 1.0,
    ) -> AsyncIterator[AudioChunk]:
        for sentence in split_sentences(text):
            yield await self.synthesize(sentence, language=language, voice=voice, speed=speed)


class FakeVADProvider:
    """In-memory energy-threshold VAD fake for unit testing."""

    def __init__(self, threshold: float = 0.02) -> None:
        self._threshold = threshold
        self._speaking = False
        self._samples_seen = 0
        self._silence_samples = 0

    def reset(self) -> None:
        self._speaking = False
        self._samples_seen = 0
        self._silence_samples = 0

    def process_frame(self, frame_16k: np.ndarray) -> VADEvent | None:
        energy = float(np.sqrt(np.mean(np.square(frame_16k)))) if frame_16k.size else 0.0
        self._samples_seen += int(frame_16k.size)
        if energy >= self._threshold:
            self._silence_samples = 0
            if not self._speaking:
                self._speaking = True
                return VADEvent(event="speech_start", sample_index=self._samples_seen)
            return None
        if self._speaking:
            self._silence_samples += int(frame_16k.size)
            if self._silence_samples >= 9600:  # 600 ms at 16 kHz
                self._speaking = False
                return VADEvent(event="speech_end", sample_index=self._samples_seen)
        return None
