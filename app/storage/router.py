"""Authenticated local storage usage and cleanup routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlmodel import Session

from app.auth.deps import get_current_user, get_db
from app.core.config import Settings, get_settings
from app.db.models import User
from app.storage.service import (
    clear_tts_cache,
    delete_old_sessions,
    get_storage_summary,
    prune_user_audio,
    sweep_orphaned_audio,
)

router = APIRouter(prefix="/api/storage", tags=["storage"])


class StorageSummaryResponse(BaseModel):
    """Owner-scoped local disk usage breakdown."""

    user_audio_bytes: int
    user_audio_files: int
    orphaned_audio_bytes: int
    orphaned_audio_files: int
    tts_cache_bytes: int
    tts_cache_files: int
    tts_cache_limit_bytes: int
    sqlite_db_bytes: int
    sessions_count: int
    turns_count: int
    disk_free_bytes: int


class StorageCleanupResponse(BaseModel):
    """Result summary for any local storage cleanup action."""

    files_deleted: int
    bytes_freed: int
    turns_updated: int = 0
    sessions_deleted: int = 0


class PruneAudioRequest(BaseModel):
    """Request body for pruning old session WAV files while keeping transcripts."""

    older_than_days: int = Field(default=30, ge=0, le=3650)


class DeleteOldSessionsRequest(BaseModel):
    """Request body for deleting old conversation sessions and their WAV files."""

    older_than_days: int = Field(default=90, ge=1, le=3650)


@router.get("/summary", response_model=StorageSummaryResponse)
async def storage_summary(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> StorageSummaryResponse:
    """Return local disk usage breakdown for the authenticated user."""
    return StorageSummaryResponse(**get_storage_summary(db, user_id=user.id, data_dir=settings.data_dir))


@router.post("/clear-tts-cache", response_model=StorageCleanupResponse)
async def storage_clear_tts_cache(
    _: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> StorageCleanupResponse:
    """Clear all cached TTS WAV entries."""
    return StorageCleanupResponse(**clear_tts_cache(settings.data_dir))


@router.post("/prune-audio", response_model=StorageCleanupResponse)
async def storage_prune_audio(
    payload: PruneAudioRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> StorageCleanupResponse:
    """Delete WAV audio older than N days while preserving transcripts and analytics."""
    return StorageCleanupResponse(
        **prune_user_audio(db, user_id=user.id, data_dir=settings.data_dir, older_than_days=payload.older_than_days)
    )


@router.post("/sweep-orphans", response_model=StorageCleanupResponse)
async def storage_sweep_orphans(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> StorageCleanupResponse:
    """Remove orphaned WAV files not referenced by any persisted turn."""
    return StorageCleanupResponse(**sweep_orphaned_audio(db, user_id=user.id, data_dir=settings.data_dir))


@router.post("/delete-old-sessions", response_model=StorageCleanupResponse)
async def storage_delete_old_sessions(
    payload: DeleteOldSessionsRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> StorageCleanupResponse:
    """Delete old conversation sessions and all associated WAV files."""
    return StorageCleanupResponse(
        **delete_old_sessions(db, user_id=user.id, data_dir=settings.data_dir, older_than_days=payload.older_than_days)
    )
