"""Deterministic py-fsrs spaced repetition replay engine and review queue service."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from fsrs import Card, Rating, Scheduler, State
from sqlmodel import Session, col, select

from app.db.models import utc_now
from app.mandarin.models import FSRSReviewLog, MandarinStudyItem

_RATING_MAP: dict[int, Rating] = {
    1: Rating.Again,
    2: Rating.Hard,
    3: Rating.Good,
    4: Rating.Easy,
}


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def replay_fsrs_logs(
    logs: list[FSRSReviewLog],
    *,
    initial_due: datetime | None = None,
) -> tuple[Card, int, int, str]:
    """Replay FSRS review logs deterministically in `(reviewed_at, id)` order.

    Returns `(final_card, reps, lapses, state_name)`.
    """
    sorted_logs = sorted(logs, key=lambda row: (_ensure_utc(row.reviewed_at), row.id))
    anchor_due = _ensure_utc(initial_due or (sorted_logs[0].reviewed_at if sorted_logs else utc_now()))
    card = Card(card_id=1, due=anchor_due)

    if not sorted_logs:
        return card, 0, 0, "new"

    scheduler = Scheduler(enable_fuzzing=False)
    reps = 0
    lapses = 0
    for log in sorted_logs:
        rating = _RATING_MAP.get(int(log.rating), Rating.Good)
        prev_state = card.state
        review_dt = _ensure_utc(log.reviewed_at)
        duration = max(0, int(log.review_duration_ms)) if log.review_duration_ms is not None else None
        card, _ = scheduler.review_card(
            card,
            rating,
            review_datetime=review_dt,
            review_duration=duration,
        )
        reps += 1
        if prev_state == State.Review and rating == Rating.Again:
            lapses += 1

    return card, reps, lapses, card.state.name.lower()


def _recompute_study_item(db: Session, item: MandarinStudyItem) -> MandarinStudyItem:
    logs = db.exec(
        select(FSRSReviewLog).where(
            FSRSReviewLog.user_id == item.user_id,
            FSRSReviewLog.study_item_id == item.id,
        )
    ).all()
    card, reps, lapses, state_name = replay_fsrs_logs(list(logs), initial_due=item.due_at)
    card_dict = card.to_dict()
    due_val = card.due if card.due is not None else utc_now()
    item.card_state_json = json.dumps(card_dict)
    item.due_at = _ensure_utc(due_val)
    item.stability = float(card.stability) if card.stability is not None else None
    item.difficulty = float(card.difficulty) if card.difficulty is not None else None
    item.reps = reps
    item.lapses = lapses
    item.state = state_name
    item.updated_at = utc_now()
    db.add(item)
    return item


def get_or_create_study_item(
    db: Session,
    *,
    user_id: str,
    item_type: str,
    target_key: str,
    hsk_level: int = 1,
) -> MandarinStudyItem:
    """Fetch existing MandarinStudyItem or initialize a new one cleanly."""
    clean_type = item_type.strip().lower()
    clean_key = target_key.strip()
    existing = db.exec(
        select(MandarinStudyItem).where(
            MandarinStudyItem.user_id == user_id,
            MandarinStudyItem.item_type == clean_type,
            MandarinStudyItem.target_key == clean_key,
        )
    ).first()
    if existing is not None:
        return existing

    initial_card = Card(card_id=1, due=utc_now())
    row = MandarinStudyItem(
        user_id=user_id,
        item_type=clean_type,
        target_key=clean_key,
        hsk_level=max(1, min(6, hsk_level)),
        card_state_json=json.dumps(initial_card.to_dict()),
        due_at=_ensure_utc(initial_card.due),
        reps=0,
        lapses=0,
        state="new",
    )
    db.add(row)
    db.flush()
    return row


def record_review_log(
    db: Session,
    *,
    user_id: str,
    item_type: str,
    target_key: str,
    rating: int,
    review_duration_ms: int = 0,
    log_id: str | None = None,
    reviewed_at: datetime | None = None,
    hsk_level: int = 1,
) -> tuple[MandarinStudyItem, FSRSReviewLog, bool]:
    """Record an FSRS review idempotently by client UUID and recompute card state via replay.

    Returns `(study_item, review_log, inserted_new)`.
    """
    if log_id:
        existing_log = db.get(FSRSReviewLog, log_id)
        if existing_log is not None:
            if existing_log.user_id != user_id:
                raise PermissionError("Review log ID belongs to another user")
            existing_item = db.get(MandarinStudyItem, existing_log.study_item_id)
            assert existing_item is not None
            return existing_item, existing_log, False

    item = get_or_create_study_item(
        db,
        user_id=user_id,
        item_type=item_type,
        target_key=target_key,
        hsk_level=hsk_level,
    )
    rev_time = _ensure_utc(reviewed_at or utc_now())
    kwargs: dict[str, Any] = {
        "user_id": user_id,
        "study_item_id": item.id,
        "rating": max(1, min(4, int(rating))),
        "review_duration_ms": max(0, int(review_duration_ms)),
        "reviewed_at": rev_time,
        "synced_at": utc_now(),
    }
    if log_id:
        kwargs["id"] = log_id

    log_row = FSRSReviewLog(**kwargs)
    db.add(log_row)
    db.flush()

    _recompute_study_item(db, item)
    db.commit()
    db.refresh(item)
    db.refresh(log_row)
    return item, log_row, True


def get_review_queue(
    db: Session,
    *,
    user_id: str,
    limit: int = 20,
    item_type: str | None = None,
    hsk_level: int | None = None,
) -> list[MandarinStudyItem]:
    """Return due study items ordered oldest due_at first."""
    now_utc = utc_now()
    stmt = select(MandarinStudyItem).where(
        MandarinStudyItem.user_id == user_id,
        MandarinStudyItem.due_at <= now_utc,
    )
    if item_type:
        stmt = stmt.where(MandarinStudyItem.item_type == item_type.strip().lower())
    if hsk_level is not None:
        stmt = stmt.where(MandarinStudyItem.hsk_level <= hsk_level)

    return list(
        db.exec(
            stmt.order_by(col(MandarinStudyItem.due_at), col(MandarinStudyItem.updated_at)).limit(
                max(1, min(100, limit))
            )
        ).all()
    )
