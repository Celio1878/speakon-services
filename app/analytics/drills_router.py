"""Routes for the interactive Mistake & Trouble-Word Drill Bank."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlmodel import Session

from app.analytics.drills_service import (
    DrillItemResponse,
    DrillStatusUpdateRequest,
    list_drill_items,
    upsert_drill_status,
)
from app.auth.deps import get_current_user, get_db
from app.db.models import User

router = APIRouter(tags=["analytics"])


@router.get("/api/analytics/drills", response_model=list[DrillItemResponse])
async def get_drill_items(
    language: str | None = Query(default=None),
    status: str | None = Query(default=None),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[DrillItemResponse]:
    """List grammar and pronunciation drill items merged with persisted mastery state."""
    return list_drill_items(db, user_id=user.id, language=language, status_filter=status)


@router.put("/api/analytics/drills/status", response_model=DrillItemResponse)
async def update_drill_item_status(
    payload: DrillStatusUpdateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DrillItemResponse:
    """Persist focus / practicing / mastered status for a drill item."""
    return upsert_drill_status(db, user_id=user.id, payload=payload)
