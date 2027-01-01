"""Conversation session CRUD, REST/WS voice turns, roleplays, and audio streaming routes."""

from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from contextlib import suppress
from datetime import datetime
from typing import Any

import numpy as np
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlmodel import Session, select

from app.auth.deps import authenticate_access_token, get_current_user, get_db, verify_device_header
from app.core.config import Settings, get_settings
from app.core.security import is_loopback_host
from app.db.models import (
    ConversationSession,
    GrammarCorrection,
    MessageTurn,
    PronunciationScore,
    RoleplayPreset,
    User,
    UserSettings,
)
from app.llm.base import PronunciationFeedback, TutorReply
from app.llm.reply_length import normalize_reply_length
from app.pipeline.audio_store import LocalAudioStore, parse_byte_range
from app.pipeline.orchestrator import TurnResult, VoiceTurnOrchestrator, create_roleplay_opening_turn
from app.pipeline.pronunciation import PronunciationResult
from app.pipeline.speech_guards import is_likely_self_echo
from app.stt.base import STTModelSize, Transcript
from app.tts.audio_utils import pcm_float_to_wav_bytes
from app.tts.base import AudioChunk
from app.vad.base import VADProvider
from app.vad.patience import get_post_tts_cooldown_ms, normalize_patience_preset

router = APIRouter(tags=["sessions"])


class RoleplayResponse(BaseModel):
    """Roleplay catalog item."""

    id: str
    slug: str
    language: str
    tier: int
    cefr_level: str
    topic: str
    title: str
    description: str
    starter_prompt: str


class CreateSessionRequest(BaseModel):
    """Create a new conversation session."""

    target_language: str = Field(default="en", pattern=r"^(en|es|zh|pt|de|it|fr)$")
    native_language: str = Field(default="pt-BR", max_length=16)
    cefr_level: str = Field(default="A2", pattern=r"^(A1|A2|B1|B2|C1|C2)$")
    topic: str = Field(default="daily life", max_length=120)
    roleplay_preset_id: str | None = None
    model_name: str | None = None
    title: str | None = Field(default=None, max_length=200)
    auto_greet: bool = True
    voice: str | None = None


class SessionSummaryResponse(BaseModel):
    """Conversation session summary."""

    id: str
    target_language: str
    native_language: str
    cefr_level: str
    topic: str
    roleplay_preset_id: str | None
    model_name: str | None
    title: str
    created_at: datetime
    updated_at: datetime


class CorrectionResponse(BaseModel):
    """Persisted inline grammar correction."""

    id: str
    original: str
    corrected: str
    explanation: str
    category: str


class TurnResponse(BaseModel):
    """Persisted turn with tutor reply, corrections, pronunciation, and audio IDs."""

    id: str
    session_id: str
    turn_index: int
    user_text: str
    assistant_reply: str
    translation: str
    pinyin: str | None
    hanzi: str | None
    user_audio_url: str | None
    assistant_audio_urls: list[str]
    corrections: list[CorrectionResponse]
    pronunciation: PronunciationResult | None
    pronunciation_feedback: PronunciationFeedback | None = None
    suggested_followups: list[str] = Field(default_factory=list)
    latency_ms: dict[str, float]
    duration_sec: float
    created_at: datetime


class SessionDetailResponse(BaseModel):
    """Conversation session with ordered turns."""

    session: SessionSummaryResponse
    turns: list[TurnResponse]


def _build_turn_response(db: Session, turn: MessageTurn, result: TurnResult | None = None) -> TurnResponse:
    if result is not None:
        corrections = result.corrections
        pron = result.pronunciation
        audio_ids = result.audio_ids
        latency = result.latency_ms
    else:
        corrections = list(db.exec(select(GrammarCorrection).where(GrammarCorrection.turn_id == turn.id)).all())
        score_row = db.exec(select(PronunciationScore).where(PronunciationScore.turn_id == turn.id)).first()
        pron = (
            PronunciationResult(
                overall_score=score_row.overall_score,
                flagged_words=json.loads(score_row.flagged_words_json),
                words=json.loads(score_row.words_json),
            )
            if score_row is not None
            else None
        )
        audio_ids = json.loads(turn.assistant_audio_ids_json)
        latency = json.loads(turn.latency_json)

    raw_pf = getattr(turn, "pronunciation_feedback_json", None)
    pron_fb = PronunciationFeedback.model_validate_json(raw_pf) if raw_pf else None
    raw_fu = getattr(turn, "suggested_followups_json", "[]")
    followups = [str(item) for item in json.loads(raw_fu or "[]") if isinstance(item, str)]

    return TurnResponse(
        id=turn.id,
        session_id=turn.session_id,
        turn_index=turn.turn_index,
        user_text=turn.user_text,
        assistant_reply=turn.assistant_reply,
        translation=turn.translation,
        pinyin=turn.pinyin,
        hanzi=turn.hanzi,
        user_audio_url=f"/api/audio/{turn.user_audio_id}" if turn.user_audio_id else None,
        assistant_audio_urls=[f"/api/audio/{aid}" for aid in audio_ids],
        corrections=[
            CorrectionResponse(
                id=c.id,
                original=c.original,
                corrected=c.corrected,
                explanation=c.explanation,
                category=c.category,
            )
            for c in corrections
        ],
        pronunciation=pron,
        pronunciation_feedback=pron_fb,
        suggested_followups=followups,
        latency_ms=latency,
        duration_sec=turn.duration_sec,
        created_at=turn.created_at,
    )


def _get_owned_session(db: Session, *, session_id: str, user_id: str) -> ConversationSession:
    conv = db.get(ConversationSession, session_id)
    if conv is None or conv.user_id != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation session not found")
    return conv


@router.get("/api/roleplays", response_model=list[RoleplayResponse])
async def list_roleplays(
    language: str | None = Query(default=None),
    cefr_level: str | None = Query(default=None),
    topic: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[RoleplayResponse]:
    """List seeded Tier 1 and Tier 2 roleplay presets."""
    stmt = select(RoleplayPreset)
    if language:
        stmt = stmt.where(RoleplayPreset.language == language.lower())
    if cefr_level:
        stmt = stmt.where(RoleplayPreset.cefr_level == cefr_level.upper())
    if topic:
        stmt = stmt.where(RoleplayPreset.topic == topic.lower())
    rows = db.exec(stmt.order_by(RoleplayPreset.tier.asc(), RoleplayPreset.slug.asc())).all()  # type: ignore[attr-defined]
    return [RoleplayResponse(**r.model_dump()) for r in rows]


@router.get("/api/sessions", response_model=list[SessionSummaryResponse])
async def list_sessions(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[SessionSummaryResponse]:
    """List user's conversation sessions newest first."""
    rows = db.exec(
        select(ConversationSession)
        .where(ConversationSession.user_id == user.id)
        .order_by(ConversationSession.updated_at.desc())  # type: ignore[attr-defined]
    ).all()
    return [SessionSummaryResponse(**r.model_dump(exclude={"user_id"})) for r in rows]


@router.post("/api/sessions", response_model=SessionSummaryResponse, status_code=status.HTTP_201_CREATED)
async def create_session(
    payload: CreateSessionRequest,
    request: Request,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> SessionSummaryResponse:
    """Create a new tutoring conversation session (auto-greeting for roleplay presets)."""
    title = payload.title
    topic = payload.topic
    cefr = payload.cefr_level
    lang = payload.target_language.lower()
    preset: RoleplayPreset | None = None

    if payload.roleplay_preset_id:
        preset = db.get(RoleplayPreset, payload.roleplay_preset_id)
        if preset is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Roleplay preset not found")
        lang = preset.language
        topic = preset.topic
        cefr = preset.cefr_level
        title = title or preset.title

    conv = ConversationSession(
        user_id=user.id,
        target_language=lang,
        native_language=payload.native_language,
        cefr_level=cefr,
        topic=topic,
        roleplay_preset_id=payload.roleplay_preset_id,
        model_name=payload.model_name,
        title=title or f"{lang.upper()} · {topic}",
    )
    db.add(conv)
    db.commit()
    db.refresh(conv)

    if preset is not None and payload.auto_greet:
        user_settings = db.get(UserSettings, user.id)
        prefs = json.loads(user_settings.voice_preferences_json or "{}") if user_settings else {}
        chosen_voice = payload.voice or (prefs.get(lang) if isinstance(prefs, dict) else None)
        speed = user_settings.tts_speed if user_settings is not None else 1.0
        await create_roleplay_opening_turn(
            db,
            conv=conv,
            preset=preset,
            tts=request.app.state.tts_provider,
            audio_store=LocalAudioStore(settings.data_dir),
            voice=chosen_voice,
            tts_speed=speed,
        )
        db.refresh(conv)
    return SessionSummaryResponse(**conv.model_dump(exclude={"user_id"}))


@router.get("/api/sessions/{session_id}", response_model=SessionDetailResponse)
async def get_session_detail(
    session_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SessionDetailResponse:
    """Fetch conversation session metadata and ordered message turns."""
    conv = _get_owned_session(db, session_id=session_id, user_id=user.id)
    turns = db.exec(
        select(MessageTurn).where(MessageTurn.session_id == conv.id).order_by(MessageTurn.turn_index.asc())  # type: ignore[attr-defined]
    ).all()
    return SessionDetailResponse(
        session=SessionSummaryResponse(**conv.model_dump(exclude={"user_id"})),
        turns=[_build_turn_response(db, t) for t in turns],
    )


@router.delete("/api/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(
    session_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> None:
    """Delete a conversation session owned by the current user and unlink its WAV files."""
    conv = _get_owned_session(db, session_id=session_id, user_id=user.id)
    turns = db.exec(select(MessageTurn).where(MessageTurn.session_id == conv.id)).all()
    audio_ids: list[str] = []
    for turn in turns:
        if turn.user_audio_id:
            audio_ids.append(turn.user_audio_id)
        try:
            parsed = json.loads(turn.assistant_audio_ids_json or "[]")
            if isinstance(parsed, list):
                audio_ids.extend(str(x) for x in parsed if x)
        except (json.JSONDecodeError, TypeError):
            pass
    db.delete(conv)
    db.commit()
    if audio_ids:
        LocalAudioStore(settings.data_dir).delete_many(user_id=user.id, audio_ids=audio_ids)


@router.post("/api/sessions/{session_id}/turn", response_model=TurnResponse)
async def submit_turn(
    session_id: str,
    request: Request,
    audio: UploadFile | None = File(default=None),
    text: str | None = Form(default=None),
    model: str | None = Form(default=None),
    voice: str | None = Form(default=None),
    tts_speed: float | None = Form(default=None),
    reply_length: str | None = Form(default=None),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TurnResponse:
    """Execute one STT -> LLM -> TTS -> SQLite turn via multipart audio or text."""
    conv = _get_owned_session(db, session_id=session_id, user_id=user.id)

    if settings.rate_limit_enabled:
        request.app.state.rate_limiter.check(f"turn:{user.id}", limit=30, window_sec=60.0)

    audio_bytes: bytes | None = None
    if audio is not None:
        raw_chunks: list[bytes] = []
        total = 0
        while True:
            block = await audio.read(65536)
            if not block:
                break
            total += len(block)
            if total > settings.max_audio_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"Audio upload exceeds {settings.max_audio_bytes} byte limit",
                )
            raw_chunks.append(block)
        audio_bytes = b"".join(raw_chunks)

    user_settings = db.get(UserSettings, user.id)
    prefs = json.loads(user_settings.voice_preferences_json or "{}") if user_settings else {}
    resolved_voice = voice or (prefs.get(conv.target_language) if isinstance(prefs, dict) else None)
    resolved_speed = tts_speed if tts_speed is not None else (user_settings.tts_speed if user_settings else 1.0)
    resolved_reply_length = normalize_reply_length(
        reply_length or (user_settings.reply_length if user_settings else "natural")
    )
    stt_size: STTModelSize = "medium" if (user_settings and user_settings.stt_model_size == "medium") else "small"
    orchestrator: VoiceTurnOrchestrator = request.app.state.orchestrator

    result = await orchestrator.execute_turn(
        db,
        conv=conv,
        audio_bytes=audio_bytes,
        text_input=text,
        model_override=model,
        voice=resolved_voice,
        stt_model_size=stt_size,
        tts_speed=max(0.5, min(2.0, float(resolved_speed))),
        reply_length=resolved_reply_length,
    )
    return _build_turn_response(db, result.turn, result=result)


@router.get("/api/audio/{audio_id}")
async def get_audio(
    audio_id: str,
    request: Request,
    user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> Response:
    """Stream owner-scoped WAV audio with HTTP Range seek support."""
    store = LocalAudioStore(settings.data_dir)
    path = store.resolve_owned_audio(user_id=user.id, audio_id=audio_id)
    if path is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audio not found")

    range_header = request.headers.get("range")
    if not range_header:
        return FileResponse(path, media_type="audio/wav", headers={"Accept-Ranges": "bytes"})

    data = path.read_bytes()
    total = len(data)
    try:
        start, end = parse_byte_range(range_header, total)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
            detail=str(exc),
            headers={"Content-Range": f"bytes */{total}"},
        ) from exc

    slice_bytes = data[start : end + 1]
    return Response(
        content=slice_bytes,
        status_code=status.HTTP_206_PARTIAL_CONTENT,
        media_type="audio/wav",
        headers={
            "Content-Range": f"bytes {start}-{end}/{total}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(len(slice_bytes)),
        },
    )


@router.websocket("/ws/sessions/{session_id}/voice")
async def voice_websocket(websocket: WebSocket, session_id: str) -> None:
    """Full-duplex PCM16 voice turn WebSocket with auth-first-message, VAD, and barge-in cancel."""
    await websocket.accept()
    engine = websocket.app.state.engine
    settings: Settings = websocket.app.state.settings
    orchestrator: VoiceTurnOrchestrator = websocket.app.state.orchestrator
    vad_factory: Any = websocket.app.state.vad_factory

    try:
        first_raw = await asyncio.wait_for(websocket.receive_text(), timeout=5.0)
        auth_msg = json.loads(first_raw)
    except Exception:  # noqa: BLE001
        await websocket.close(code=4401)
        return

    if not isinstance(auth_msg, dict) or auth_msg.get("type") != "auth" or not isinstance(auth_msg.get("token"), str):
        await websocket.close(code=4401)
        return

    client_host = websocket.client.host if websocket.client else None
    with Session(engine) as db:
        if not is_loopback_host(client_host):
            device = verify_device_header(db, auth_msg.get("device"))
            if device is None:
                await websocket.close(code=4401)
                return

        user = authenticate_access_token(db, auth_msg["token"])
        if user is None:
            await websocket.close(code=4401)
            return
        conv = db.get(ConversationSession, session_id)
        if conv is None or conv.user_id != user.id:
            await websocket.close(code=4404)
            return
        user_settings = db.get(UserSettings, user.id)
        prefs = json.loads(user_settings.voice_preferences_json or "{}") if user_settings else {}
        tts_speed = float(auth_msg.get("tts_speed", user_settings.tts_speed if user_settings else 1.0))
        hands_free = bool(auth_msg.get("hands_free", user_settings.hands_free if user_settings else False))
        vad_patience = normalize_patience_preset(
            auth_msg.get("vad_patience") or (user_settings.vad_patience if user_settings else "natural")
        )
        reply_length = normalize_reply_length(
            auth_msg.get("reply_length") or (user_settings.reply_length if user_settings else "natural")
        )
        selected_voice: str | None = auth_msg.get("voice") or (
            prefs.get(conv.target_language) if isinstance(prefs, dict) else None
        )
        stt_size: STTModelSize = (
            "medium"
            if (auth_msg.get("stt_model_size") or (user_settings.stt_model_size if user_settings else "small"))
            == "medium"
            else "small"
        )
        headphones_mode = bool(auth_msg.get("headphones_mode", False))
        user_id = user.id

    await websocket.send_json(
        {"type": "ready", "session_id": session_id, "hands_free": hands_free, "vad_patience": vad_patience}
    )

    pcm_buffer = bytearray()
    vad_residual = bytearray()
    pre_roll: deque[bytes] = deque(maxlen=10)
    speech_active = False
    playback_active = False
    last_tts_ended_at = 0.0
    last_tutor_reply = ""
    vad: VADProvider | None = vad_factory() if hands_free else None
    if vad is not None:
        if hasattr(vad, "set_patience"):
            vad.set_patience(vad_patience)
        vad.reset()

    active_turn_task: asyncio.Task[None] | None = None

    async def _cancel_active() -> None:
        nonlocal active_turn_task
        if active_turn_task is not None and not active_turn_task.done():
            active_turn_task.cancel()
            with suppress(asyncio.CancelledError):
                await active_turn_task
        active_turn_task = None

    async def _run_buffered_turn(pcm_bytes: bytes) -> None:
        nonlocal last_tutor_reply, last_tts_ended_at
        if not pcm_bytes:
            return
        try:
            arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            wav_bytes = pcm_float_to_wav_bytes(arr, sample_rate=16000)

            async def _on_stt(transcript: Transcript, pron: PronunciationResult) -> None:
                if not headphones_mode and last_tutor_reply and last_tts_ended_at > 0:
                    elapsed_ms = (time.monotonic() - last_tts_ended_at) * 1000.0
                    if is_likely_self_echo(transcript.text, last_tutor_reply, elapsed_ms):
                        await websocket.send_json({"type": "echo.ignored"})
                        raise asyncio.CancelledError("echo_ignored")
                await websocket.send_json(
                    {"type": "stt.final", "text": transcript.text, "pronunciation": pron.model_dump()}
                )

            async def _on_llm(reply: TutorReply) -> None:
                nonlocal last_tutor_reply
                last_tutor_reply = reply.reply
                await websocket.send_json({"type": "llm.reply", "reply": reply.model_dump()})

            async def _on_tts(chunk_id: str, chunk: AudioChunk) -> None:
                await websocket.send_json(
                    {
                        "type": "tts.chunk",
                        "audio_id": chunk_id,
                        "audio_url": f"/api/audio/{chunk_id}",
                        "voice": chunk.voice,
                        "provider": chunk.provider,
                        "sample_rate": chunk.sample_rate,
                        "text": chunk.text,
                    }
                )
                await websocket.send_bytes(chunk.wav_bytes)

            with Session(engine) as turn_db:
                conv_row = turn_db.get(ConversationSession, session_id)
                if conv_row is None or conv_row.user_id != user_id:
                    return
                if settings.rate_limit_enabled:
                    websocket.app.state.rate_limiter.check(f"turn:{user_id}", limit=30, window_sec=60.0)
                result = await orchestrator.execute_turn(
                    turn_db,
                    conv=conv_row,
                    audio_bytes=wav_bytes,
                    voice=selected_voice,
                    stt_model_size=stt_size,
                    tts_speed=max(0.5, min(2.0, tts_speed)),
                    reply_length=reply_length,
                    on_stt=_on_stt,
                    on_llm=_on_llm,
                    on_tts_chunk=_on_tts,
                )
                last_tts_ended_at = time.monotonic()
                await websocket.send_json(
                    {"type": "turn.done", "turn_id": result.turn.id, "latency_ms": result.latency_ms}
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            with suppress(Exception):
                await websocket.send_json({"type": "error", "detail": str(exc)})

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            raw_bytes = message.get("bytes")
            if raw_bytes is not None:
                if vad is None:
                    if len(pcm_buffer) + len(raw_bytes) > settings.max_audio_bytes:
                        await websocket.send_json({"type": "error", "detail": "Audio buffer limit exceeded"})
                        pcm_buffer.clear()
                        continue
                    pcm_buffer.extend(raw_bytes)
                    continue

                if not headphones_mode and (
                    playback_active
                    or (
                        last_tts_ended_at > 0
                        and (time.monotonic() - last_tts_ended_at) * 1000.0 < get_post_tts_cooldown_ms(vad_patience)
                    )
                ):
                    continue

                vad_residual.extend(raw_bytes)
                frame_bytes = 512 * 2  # 512 samples * int16
                while len(vad_residual) >= frame_bytes:
                    frame_raw = bytes(vad_residual[:frame_bytes])
                    del vad_residual[:frame_bytes]
                    frame_f32 = np.frombuffer(frame_raw, dtype=np.int16).astype(np.float32) / 32768.0
                    ev = vad.process_frame(frame_f32)
                    if ev is not None and ev.event == "speech_start":
                        speech_active = True
                        await websocket.send_json({"type": "vad.state", "speaking": True})
                        if active_turn_task is not None and not active_turn_task.done():
                            await _cancel_active()
                            await websocket.send_json({"type": "cancelled"})
                        for rolled in pre_roll:
                            if len(pcm_buffer) + len(rolled) <= settings.max_audio_bytes:
                                pcm_buffer.extend(rolled)
                        pre_roll.clear()

                    if speech_active:
                        if len(pcm_buffer) + len(frame_raw) > settings.max_audio_bytes:
                            await websocket.send_json({"type": "error", "detail": "Audio buffer limit exceeded"})
                            pcm_buffer.clear()
                            pre_roll.clear()
                            speech_active = False
                            vad.reset()
                            continue
                        pcm_buffer.extend(frame_raw)
                        if ev is not None and ev.event == "speech_end":
                            speech_active = False
                            await websocket.send_json({"type": "vad.state", "speaking": False})
                            payload_pcm = bytes(pcm_buffer)
                            pcm_buffer.clear()
                            pre_roll.clear()
                            vad.reset()
                            await _cancel_active()
                            active_turn_task = asyncio.create_task(_run_buffered_turn(payload_pcm))
                    else:
                        pre_roll.append(frame_raw)
                continue

            raw_text = message.get("text")
            if raw_text is not None:
                ctrl = json.loads(raw_text)
                if not isinstance(ctrl, dict):
                    continue
                action = ctrl.get("type")
                if action == "playback":
                    playback_active = bool(ctrl.get("active", False))
                    if not playback_active:
                        last_tts_ended_at = time.monotonic()
                        if vad is not None:
                            vad.reset()
                        vad_residual.clear()
                        pre_roll.clear()
                elif action == "config":
                    if "vad_patience" in ctrl:
                        vad_patience = normalize_patience_preset(str(ctrl["vad_patience"]))
                        if vad is not None and hasattr(vad, "set_patience"):
                            vad.set_patience(vad_patience)
                    if "voice" in ctrl:
                        selected_voice = str(ctrl["voice"]) if ctrl["voice"] else None
                    if "tts_speed" in ctrl and isinstance(ctrl["tts_speed"], (int, float)):
                        tts_speed = float(ctrl["tts_speed"])
                    if "reply_length" in ctrl:
                        reply_length = normalize_reply_length(str(ctrl["reply_length"]))
                    if "headphones_mode" in ctrl:
                        headphones_mode = bool(ctrl["headphones_mode"])
                elif action == "cancel":
                    speech_active = False
                    pcm_buffer.clear()
                    vad_residual.clear()
                    pre_roll.clear()
                    if vad is not None:
                        vad.reset()
                    await _cancel_active()
                    await websocket.send_json({"type": "cancelled"})
                elif action == "end":
                    speech_active = False
                    payload_pcm = bytes(pcm_buffer)
                    pcm_buffer.clear()
                    vad_residual.clear()
                    pre_roll.clear()
                    if vad is not None:
                        vad.reset()
                    await _cancel_active()
                    active_turn_task = asyncio.create_task(_run_buffered_turn(payload_pcm))
    except WebSocketDisconnect:
        pass
    finally:
        await _cancel_active()
