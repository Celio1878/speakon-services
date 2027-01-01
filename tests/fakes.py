"""Deterministic in-memory fake AI providers for CPU-only CI testing."""

from __future__ import annotations

from collections.abc import AsyncIterator

import numpy as np

from app.llm.base import ChatMessage, ModelInfo, TModel, TutorReply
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
        self.last_num_predict: int | None = None
        self.last_num_ctx: int | None = None

    async def list_models(self) -> list[ModelInfo]:
        return list(self._models)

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
        self.last_num_predict = num_predict
        self.last_num_ctx = num_ctx
        if target_language.lower() == "zh":
            reply = TutorReply(reply="你好！今天怎么样？", translation="Olá! Como você está hoje?")
            return enrich_mandarin_reply(reply)
        return TutorReply(
            reply="That sounds great! Tell me more about your day.",
            translation="Isso parece ótimo! Me conte mais sobre o seu dia.",
        )

    async def chat_json(
        self,
        messages: list[ChatMessage],
        response_model: type[TModel],
        *,
        model: str | None = None,
        think: bool = False,
        num_predict: int = 700,
    ) -> TModel:
        """Return deterministic Pydantic JSON fixtures for Mandarin AI tests."""
        name = response_model.__name__
        user_prompt = next((m.content for m in messages if m.role == "user"), "")
        if name == "SentenceDissectionResult":
            return response_model.model_validate(
                {
                    "sentence": "我在家喝热茶。",
                    "literal_gloss": "I at home drink hot tea.",
                    "natural_translation": "Eu bebo chá quente em casa.",
                    "syntax_summary": "Subject + 在 Place + Verb + Object word order.",
                    "particle_rationale": "在 introduces location before the verb 喝.",
                    "segments": [
                        {"word": "我", "pinyin": "wǒ", "role": "Subject", "gloss": "I"},
                        {"word": "在家", "pinyin": "zài jiā", "role": "Location", "gloss": "at home"},
                        {"word": "喝", "pinyin": "hē", "role": "Verb", "gloss": "drink"},
                        {"word": "热茶", "pinyin": "rè chá", "role": "Object", "gloss": "hot tea"},
                    ],
                    "grammar_rule_ids": ["hsk1-zai-location"],
                }
            )
        if name == "NuanceComparisonResult":
            return response_model.model_validate(
                {
                    "words": ["帮", "帮忙"],
                    "summary": "帮 takes a direct person object while 帮忙 is separable.",
                    "register_notes": "Spoken conversational Mandarin prefers 帮我个忙.",
                    "cultural_pragmatics": "Adding 一下 softens requests warmly.",
                    "profiles": [
                        {
                            "word": "帮",
                            "pinyin": "bāng",
                            "core_meaning": "to help someone",
                            "usage_register": "spoken",
                            "grammar_pattern": "帮 + Person + Verb",
                            "when_to_use": "When mentioning who receives help directly.",
                        },
                        {
                            "word": "帮忙",
                            "pinyin": "bāngmáng",
                            "core_meaning": "to lend a hand",
                            "usage_register": "spoken",
                            "grammar_pattern": "帮 + (Person) + 忙",
                            "when_to_use": "When 'help' stands alone without a direct person object after 忙.",
                        },
                    ],
                    "examples": [
                        {
                            "zh": "请帮我看一下。",
                            "pinyin": "Qǐng bāng wǒ kàn yíxià.",
                            "translation": "Please help me take a look.",
                            "highlighted_word": "帮",
                        }
                    ],
                }
            )
        if name == "CompositionCoachResult":
            return response_model.model_validate(
                {
                    "original": user_prompt,
                    "corrected": "昨天我在家喝茶。",
                    "natural_native": "昨天我在家泡了一杯热茶。",
                    "score": 88,
                    "grammar_feedback": "Place time and location phrases before the verb.",
                    "register_feedback": "Conversational and polite.",
                    "rewrites": [
                        {
                            "style": "natural",
                            "zh": "昨天我在家泡了一杯热茶。",
                            "pinyin": "Zuótiān wǒ zài jiā pào le yì bēi rè chá.",
                            "explanation": "泡茶 sounds idiomatic for brewing tea.",
                        }
                    ],
                }
            )
        if name == "GradedStoryDraft":
            return response_model.model_validate(
                {
                    "title_zh": "早上的茶",
                    "title_translation": "Morning Tea",
                    "sentences": [
                        {
                            "simplified": "今天早上天气很好。",
                            "translation": "The weather is nice this morning.",
                        },
                        {
                            "simplified": "我在家喝热茶。",
                            "translation": "I drink hot tea at home.",
                        },
                        {
                            "simplified": "我的朋友来看书。",
                            "translation": "My friend comes to read.",
                        },
                    ],
                }
            )
        if name == "DebriefCoachResponse":
            return response_model.model_validate(
                {
                    "strengths": ["Clear natural rhythm", "Good everyday vocabulary"],
                    "top_fixes": ["Check verb tense consistency", "Pause slightly before long phrases"],
                    "next_challenge": "Describe your ideal weekend in 3 connected sentences.",
                }
            )
        if name == "HintDraft":
            return response_model.model_validate(
                {
                    "hints": [
                        {"text": "I usually drink coffee first.", "translation": "Geralmente tomo café primeiro."},
                        {"text": "I wake up around seven.", "translation": "Acordo por volta das sete."},
                        {"text": "Then I go for a walk.", "translation": "Depois vou caminhar."},
                    ]
                }
            )
        if name == "SimplifyDraft":
            return response_model.model_validate(
                {
                    "simplified_reply": "Tell me about your morning.",
                    "translation": "Me conte sobre a sua manhã.",
                }
            )
        raise ValueError(f"Unsupported chat_json response model in FakeLLMProvider: {name}")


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
