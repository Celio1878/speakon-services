"""Shared voice/text turn orchestrator executing STT -> LLM -> Pinyin -> TTS -> SQLite."""

from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from fastapi import HTTPException, status
from sqlmodel import Session, select

from app.core.config import Settings
from app.db.models import (
    ConversationSession,
    GrammarCorrection,
    MessageTurn,
    PronunciationScore,
    RoleplayPreset,
    new_uuid,
    utc_now,
)
from app.llm.base import ChatMessage, LLMProvider, TutorReply
from app.llm.pinyin import enrich_mandarin_reply
from app.llm.prompts import build_tutor_messages
from app.llm.reply_length import resolve_turn_budget
from app.pipeline.audio_store import LocalAudioStore
from app.pipeline.pronunciation import PronunciationResult, compute_pronunciation_score
from app.pipeline.speech_guards import clean_whisper_transcript
from app.stt.base import STTModelSize, STTProvider, Transcript
from app.tts.base import AudioChunk, TTSProvider


@dataclass(slots=True)
class TurnResult:
    """Completed conversational turn with persisted records and synthesized audio chunks."""

    turn: MessageTurn
    corrections: list[GrammarCorrection]
    pronunciation: PronunciationResult | None
    audio_ids: list[str]
    audio_chunks: list[AudioChunk]
    latency_ms: dict[str, float]


class VoiceTurnOrchestrator:
    """Coordinates STT, LLM, Pinyin enrichment, TTS streaming, and SQLite persistence."""

    def __init__(
        self,
        *,
        settings: Settings,
        stt: STTProvider,
        llm: LLMProvider,
        tts: TTSProvider,
        audio_store: LocalAudioStore,
    ) -> None:
        self._settings = settings
        self._stt = stt
        self._llm = llm
        self._tts = tts
        self._audio_store = audio_store

    async def execute_turn(
        self,
        db: Session,
        *,
        conv: ConversationSession,
        audio_bytes: bytes | None = None,
        text_input: str | None = None,
        model_override: str | None = None,
        voice: str | None = None,
        stt_model_size: STTModelSize = "small",
        tts_speed: float = 1.0,
        reply_length: str = "natural",
        on_stt: Callable[[Transcript, PronunciationResult], Awaitable[None]] | None = None,
        on_llm: Callable[[TutorReply], Awaitable[None]] | None = None,
        on_tts_chunk: Callable[[str, AudioChunk], Awaitable[None]] | None = None,
    ) -> TurnResult:
        """Run a full voice or text turn and persist turn, corrections, and pronunciation."""
        t_start = time.perf_counter()
        latency_ms: dict[str, float] = {}

        user_audio_id: str | None = None
        pronunciation: PronunciationResult | None = None
        duration_sec = 0.0

        if audio_bytes is not None:
            if len(audio_bytes) > self._settings.max_audio_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"Audio exceeds {self._settings.max_audio_bytes} byte limit",
                )
            t_stt_0 = time.perf_counter()
            transcript = await self._stt.transcribe(
                audio_bytes,
                language_hint=conv.target_language,
                model_size=stt_model_size,
            )
            latency_ms["stt_ms"] = round((time.perf_counter() - t_stt_0) * 1000.0, 1)

            duration_sec = transcript.duration_sec
            if duration_sec > self._settings.max_audio_seconds:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"Audio duration {duration_sec:.1f}s exceeds {self._settings.max_audio_seconds:.0f}s limit",
                )
            user_text = clean_whisper_transcript(transcript.text, duration_sec)
            if not user_text:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="No clear speech detected in audio input",
                )
            user_audio_id = new_uuid()
            self._audio_store.save_audio(user_id=conv.user_id, audio_id=user_audio_id, audio_bytes=audio_bytes)
            pronunciation = compute_pronunciation_score(transcript)
            if on_stt is not None:
                await on_stt(transcript, pronunciation)
        elif text_input is not None:
            user_text = text_input.strip()
            if not user_text:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Text input cannot be empty"
                )
            if len(user_text) > self._settings.max_text_chars:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Text exceeds {self._settings.max_text_chars} character limit",
                )
        else:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Provide either audio or text for a turn",
            )

        prior_turns = db.exec(
            select(MessageTurn).where(MessageTurn.session_id == conv.id).order_by(MessageTurn.turn_index.asc())  # type: ignore[attr-defined]
        ).all()
        history_msgs: list[ChatMessage] = []
        for past in prior_turns[-14:]:
            if past.user_text.strip():
                history_msgs.append(ChatMessage(role="user", content=past.user_text))
            history_msgs.append(ChatMessage(role="assistant", content=past.assistant_reply))

        roleplay_directive: str | None = None
        if conv.roleplay_preset_id:
            preset = db.get(RoleplayPreset, conv.roleplay_preset_id)
            if preset is not None:
                roleplay_directive = f"{preset.title} — {preset.system_directive}"

        budget = resolve_turn_budget(reply_length, user_text)
        messages = build_tutor_messages(
            user_text,
            target_language=conv.target_language,
            native_language=conv.native_language,
            cefr_level=conv.cefr_level,
            topic=conv.topic,
            roleplay=roleplay_directive,
            history=history_msgs,
            low_confidence_words=pronunciation.flagged_words if pronunciation else None,
            reply_length=reply_length,
        )

        selected_model = model_override or conv.model_name or self._settings.llm_fast_model
        t_llm_0 = time.perf_counter()
        reply = await self._llm.chat(
            messages,
            model=selected_model,
            target_language=conv.target_language,
            think=False,
            num_predict=budget.num_predict,
            num_ctx=budget.num_ctx,
        )
        if conv.target_language.lower() == "zh":
            reply = enrich_mandarin_reply(reply)
        latency_ms["llm_ms"] = round((time.perf_counter() - t_llm_0) * 1000.0, 1)
        if on_llm is not None:
            await on_llm(reply)

        t_tts_0 = time.perf_counter()
        audio_ids: list[str] = []
        audio_chunks: list[AudioChunk] = []
        async for chunk in self._tts.synthesize_stream(
            reply.reply,
            language=conv.target_language,
            voice=voice,
            speed=tts_speed,
        ):
            chunk_id = new_uuid()
            self._audio_store.save_audio(user_id=conv.user_id, audio_id=chunk_id, audio_bytes=chunk.wav_bytes)
            audio_ids.append(chunk_id)
            audio_chunks.append(chunk)
            if on_tts_chunk is not None:
                await on_tts_chunk(chunk_id, chunk)
        latency_ms["tts_ms"] = round((time.perf_counter() - t_tts_0) * 1000.0, 1)
        latency_ms["total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)

        turn = MessageTurn(
            session_id=conv.id,
            user_id=conv.user_id,
            turn_index=len(prior_turns),
            user_text=user_text,
            assistant_reply=reply.reply,
            translation=reply.translation,
            pinyin=reply.pinyin,
            hanzi=reply.hanzi,
            user_audio_id=user_audio_id,
            assistant_audio_ids_json=json.dumps(audio_ids),
            pronunciation_feedback_json=(
                reply.pronunciation_feedback.model_dump_json() if reply.pronunciation_feedback is not None else None
            ),
            suggested_followups_json=json.dumps(reply.suggested_followups[:3]),
            latency_json=json.dumps(latency_ms),
            duration_sec=duration_sec,
        )
        db.add(turn)
        db.flush()

        saved_corrections: list[GrammarCorrection] = []
        for item in reply.corrections:
            corr = GrammarCorrection(
                turn_id=turn.id,
                original=item.original,
                corrected=item.corrected,
                explanation=item.explanation,
                category=item.category,
            )
            db.add(corr)
            saved_corrections.append(corr)

        if pronunciation is not None:
            score_row = PronunciationScore(
                turn_id=turn.id,
                user_id=conv.user_id,
                language=conv.target_language,
                overall_score=pronunciation.overall_score,
                flagged_words_json=json.dumps(pronunciation.flagged_words),
                words_json=json.dumps([w.model_dump() for w in pronunciation.words]),
            )
            db.add(score_row)

        conv.updated_at = utc_now()
        db.add(conv)
        db.commit()
        db.refresh(turn)

        return TurnResult(
            turn=turn,
            corrections=saved_corrections,
            pronunciation=pronunciation,
            audio_ids=audio_ids,
            audio_chunks=audio_chunks,
            latency_ms=latency_ms,
        )


async def create_roleplay_opening_turn(
    db: Session,
    *,
    conv: ConversationSession,
    preset: RoleplayPreset,
    tts: TTSProvider,
    audio_store: LocalAudioStore,
    voice: str | None = None,
    tts_speed: float = 1.0,
) -> MessageTurn:
    """Create Turn 0 with the roleplay starter_prompt and optional synthesized audio."""
    reply = TutorReply(reply=preset.starter_prompt, translation="", suggested_followups=[])
    if conv.target_language.lower() == "zh":
        reply = enrich_mandarin_reply(reply)

    audio_ids: list[str] = []
    try:
        async for chunk in tts.synthesize_stream(
            reply.reply,
            language=conv.target_language,
            voice=voice,
            speed=tts_speed,
        ):
            chunk_id = new_uuid()
            audio_store.save_audio(user_id=conv.user_id, audio_id=chunk_id, audio_bytes=chunk.wav_bytes)
            audio_ids.append(chunk_id)
    except Exception:  # noqa: BLE001
        pass

    turn = MessageTurn(
        session_id=conv.id,
        user_id=conv.user_id,
        turn_index=0,
        user_text="",
        assistant_reply=reply.reply,
        translation="",
        pinyin=reply.pinyin,
        hanzi=reply.hanzi,
        user_audio_id=None,
        assistant_audio_ids_json=json.dumps(audio_ids),
        suggested_followups_json="[]",
        latency_json="{}",
        duration_sec=0.0,
    )
    db.add(turn)
    conv.updated_at = utc_now()
    db.add(conv)
    db.commit()
    db.refresh(turn)
    return turn
