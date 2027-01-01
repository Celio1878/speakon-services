"""Voice catalog, cached preview synthesis, and on-demand coaching assist routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from pydantic import BaseModel, Field
from sqlmodel import Session

from app.auth.deps import get_current_user, get_db
from app.core.config import Settings, get_settings
from app.db.models import ConversationSession, User
from app.pipeline.assist import AssistRequest, AssistResponse, generate_coaching_assist
from app.tts.voice_catalog import VOICE_PREVIEW_SAMPLES, VoiceOption, list_voices, resolve_voice

router = APIRouter(tags=["voices"])


class VoicePreviewRequest(BaseModel):
    """Request to synthesize and cache a short voice preview clip."""

    language: str = Field(pattern=r"^(en|es|zh|pt|de|it|fr)$")
    voice: str | None = None
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    text: str | None = Field(default=None, max_length=240)


@router.get("/api/voices", response_model=list[VoiceOption])
async def get_voices(language: str | None = Query(default=None)) -> list[VoiceOption]:
    """List curated zero-extra-VRAM TTS voice options."""
    return list_voices(language)


@router.post("/api/voices/preview")
async def preview_voice(
    payload: VoicePreviewRequest,
    request: Request,
    settings: Settings = Depends(get_settings),
) -> Response:
    """Synthesize a short cached WAV preview for the selected voice."""
    if settings.rate_limit_enabled:
        client_host = request.client.host if request.client else "unknown"
        request.app.state.rate_limiter.check(f"preview:{client_host}", limit=30, window_sec=60.0)
    lang = payload.language.lower()
    resolved_voice = resolve_voice(lang, payload.voice)
    sample_text = (payload.text or "").strip() or VOICE_PREVIEW_SAMPLES.get(lang, VOICE_PREVIEW_SAMPLES["en"])
    chunk = await request.app.state.tts_provider.synthesize(
        sample_text,
        language=lang,
        voice=resolved_voice,
        speed=payload.speed,
    )
    return Response(
        content=chunk.wav_bytes,
        media_type="audio/wav",
        headers={
            "X-SpeakOn-Voice": chunk.voice,
            "X-SpeakOn-Provider": chunk.provider,
            "X-SpeakOn-Fallback": "true" if chunk.fallback else "false",
            "X-SpeakOn-Cache": "hit" if chunk.cache_hit else "miss",
        },
    )


@router.post("/api/sessions/{session_id}/assist", response_model=AssistResponse)
async def session_assist(
    session_id: str,
    payload: AssistRequest,
    request: Request,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AssistResponse:
    """Generate contextual reply hints or simplify the latest tutor turn without persisting."""
    conv = db.get(ConversationSession, session_id)
    if conv is None or conv.user_id != user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation session not found")
    if settings.rate_limit_enabled:
        request.app.state.rate_limiter.check(f"assist:{user.id}", limit=20, window_sec=60.0)
    return await generate_coaching_assist(
        db,
        conv=conv,
        llm=request.app.state.llm_provider,
        mode=payload.mode,
        model_override=payload.model,
    )
