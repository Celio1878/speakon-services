"""Routes for instant Post-Session Debrief scorecard and on-demand AI Coach takeaways."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel
from sqlmodel import Session

from app.auth.deps import get_current_user, get_db
from app.core.config import Settings, get_settings
from app.db.models import ConversationSession, User
from app.sessions.debrief_service import (
    DebriefCoachResponse,
    SessionDebriefResponse,
    compute_session_debrief,
    generate_debrief_coach_note,
)

router = APIRouter(tags=["sessions"])


class DebriefCoachRequest(BaseModel):
    model: str | None = None


def _owned_session(db: Session, session_id: str, user_id: str) -> ConversationSession:
    conv = db.get(ConversationSession, session_id)
    if conv is None or conv.user_id != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation session not found")
    return conv


@router.get("/api/sessions/{session_id}/debrief", response_model=SessionDebriefResponse)
async def get_session_debrief(
    session_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SessionDebriefResponse:
    """Return instant quantitative Post-Session Debrief scorecard."""
    conv = _owned_session(db, session_id, user.id)
    return compute_session_debrief(db, conv=conv)


@router.post("/api/sessions/{session_id}/debrief/coach", response_model=DebriefCoachResponse)
async def get_debrief_coach(
    session_id: str,
    payload: DebriefCoachRequest,
    request: Request,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> DebriefCoachResponse:
    """Generate optional on-demand AI Coach takeaways for this session."""
    conv = _owned_session(db, session_id, user.id)
    if settings.rate_limit_enabled:
        request.app.state.rate_limiter.check(f"debrief_coach:{user.id}", limit=15, window_sec=60.0)
    return await generate_debrief_coach_note(
        db, conv=conv, llm=request.app.state.llm_provider, model_override=payload.model
    )
