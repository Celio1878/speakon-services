"""Pure local storage accounting, orphan sweeping, audio pruning, and cache hygiene helpers."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import Engine
from sqlmodel import Session, select

from app.db.models import ConversationSession, MessageTurn, UserSettings
from app.pipeline.audio_store import LocalAudioStore
from app.tts.cache import DEFAULT_CACHE_MAX_BYTES, TTSDiskCache


def _extract_turn_audio_ids(turn: MessageTurn) -> list[str]:
    ids: list[str] = []
    if turn.user_audio_id:
        ids.append(turn.user_audio_id)
    try:
        parsed = json.loads(turn.assistant_audio_ids_json or "[]")
        if isinstance(parsed, list):
            ids.extend(str(x) for x in parsed if x)
    except (json.JSONDecodeError, TypeError):
        pass
    return ids


def collect_referenced_audio_ids(db: Session, *, user_id: str) -> set[str]:
    """Return all WAV UUIDs referenced by persisted turns belonging to user_id."""
    turns = db.exec(select(MessageTurn).where(MessageTurn.user_id == user_id)).all()
    refs: set[str] = set()
    for turn in turns:
        refs.update(_extract_turn_audio_ids(turn))
    return refs


def get_storage_summary(db: Session, *, user_id: str, data_dir: Path) -> dict[str, int]:
    """Compute exact owner-scoped storage usage across audio, TTS cache, and SQLite."""
    ref_ids = collect_referenced_audio_ids(db, user_id=user_id)
    user_dir = (data_dir / "audio" / user_id).resolve()
    audio_files, audio_bytes, orphan_files, orphan_bytes = 0, 0, 0, 0
    if user_dir.is_dir():
        for entry in user_dir.iterdir():
            if not entry.is_file() or entry.suffix != ".wav" or entry.name.startswith(".tmp-"):
                continue
            size = entry.stat().st_size
            audio_files, audio_bytes = audio_files + 1, audio_bytes + size
            if entry.stem not in ref_ids:
                orphan_files, orphan_bytes = orphan_files + 1, orphan_bytes + size
    cache = TTSDiskCache(data_dir / "tts_cache")
    cache_files, cache_bytes = cache.stats()
    db_names = ("speakon.db", "speakon.db-wal", "speakon.db-shm")
    db_bytes = sum((data_dir / n).stat().st_size for n in db_names if (data_dir / n).is_file())
    sessions_count = len(db.exec(select(ConversationSession.id).where(ConversationSession.user_id == user_id)).all())
    turns_count = len(db.exec(select(MessageTurn.id).where(MessageTurn.user_id == user_id)).all())
    disk_free = shutil.disk_usage(data_dir).free if data_dir.exists() else 0
    return {
        "user_audio_bytes": audio_bytes,
        "user_audio_files": audio_files,
        "orphaned_audio_bytes": orphan_bytes,
        "orphaned_audio_files": orphan_files,
        "tts_cache_bytes": cache_bytes,
        "tts_cache_files": cache_files,
        "tts_cache_limit_bytes": DEFAULT_CACHE_MAX_BYTES,
        "sqlite_db_bytes": db_bytes,
        "sessions_count": sessions_count,
        "turns_count": turns_count,
        "disk_free_bytes": disk_free,
    }


def prune_user_audio(db: Session, *, user_id: str, data_dir: Path, older_than_days: int) -> dict[str, int]:
    """Delete WAV files for old turns while keeping transcripts, corrections, and analytics."""
    cutoff = datetime.now(UTC) - timedelta(days=older_than_days) if older_than_days > 0 else None
    turns = db.exec(select(MessageTurn).where(MessageTurn.user_id == user_id)).all()
    to_delete: list[str] = []
    updated = 0
    for turn in turns:
        created = turn.created_at if turn.created_at.tzinfo else turn.created_at.replace(tzinfo=UTC)
        if cutoff is not None and created > cutoff:
            continue
        ids = _extract_turn_audio_ids(turn)
        if not ids:
            continue
        to_delete.extend(ids)
        turn.user_audio_id = None
        turn.assistant_audio_ids_json = "[]"
        db.add(turn)
        updated += 1
    db.commit()
    files_deleted, bytes_freed = LocalAudioStore(data_dir).delete_many(user_id=user_id, audio_ids=to_delete)
    return {"files_deleted": files_deleted, "bytes_freed": bytes_freed, "turns_updated": updated}


def sweep_orphaned_audio(db: Session, *, user_id: str, data_dir: Path) -> dict[str, int]:
    """Unlink WAV files under user's audio directory not referenced by any turn."""
    ref_ids = collect_referenced_audio_ids(db, user_id=user_id)
    user_dir = (data_dir / "audio" / user_id).resolve()
    deleted, freed = 0, 0
    if user_dir.is_dir():
        for entry in list(user_dir.iterdir()):
            is_orphan_wav = entry.is_file() and entry.suffix == ".wav" and not entry.name.startswith(".tmp-")
            if is_orphan_wav and entry.stem not in ref_ids:
                freed, deleted = freed + entry.stat().st_size, deleted + 1
                entry.unlink(missing_ok=True)
    return {"files_deleted": deleted, "bytes_freed": freed}


def clear_tts_cache(data_dir: Path) -> dict[str, int]:
    """Remove all cached TTS WAV files from data_dir/tts_cache."""
    deleted, freed = TTSDiskCache(data_dir / "tts_cache").clear()
    return {"files_deleted": deleted, "bytes_freed": freed}


def delete_old_sessions(db: Session, *, user_id: str, data_dir: Path, older_than_days: int) -> dict[str, int]:
    """Delete conversation sessions older than older_than_days along with their WAV files."""
    cutoff = datetime.now(UTC) - timedelta(days=older_than_days)
    sessions = db.exec(select(ConversationSession).where(ConversationSession.user_id == user_id)).all()
    audio_ids: list[str] = []
    deleted_sessions = 0
    for conv in sessions:
        updated = conv.updated_at if conv.updated_at.tzinfo else conv.updated_at.replace(tzinfo=UTC)
        if updated > cutoff:
            continue
        turns = db.exec(select(MessageTurn).where(MessageTurn.session_id == conv.id)).all()
        for turn in turns:
            audio_ids.extend(_extract_turn_audio_ids(turn))
        db.delete(conv)
        deleted_sessions += 1
    db.commit()
    files_deleted, bytes_freed = LocalAudioStore(data_dir).delete_many(user_id=user_id, audio_ids=audio_ids)
    return {"sessions_deleted": deleted_sessions, "files_deleted": files_deleted, "bytes_freed": bytes_freed}


def run_startup_hygiene(engine: Engine, data_dir: Path) -> None:
    """Enforce TTS cache cap/TTL + legacy v1 purge and per-user audio_retention_days on startup."""
    TTSDiskCache(data_dir / "tts_cache").evict_if_needed()
    with Session(engine) as db:
        settings_rows = db.exec(select(UserSettings).where(UserSettings.audio_retention_days > 0)).all()
        for row in settings_rows:
            prune_user_audio(db, user_id=row.user_id, data_dir=data_dir, older_than_days=row.audio_retention_days)
