"""Daily streaks, speaking time, and pronunciation trend endpoints."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlmodel import Session, select

from app.analytics.coaching_insights import CoachingInsightsResponse, compute_coaching_insights
from app.auth.deps import get_current_user, get_db
from app.db.models import MessageTurn, PronunciationScore, User, UserSettings

router = APIRouter(tags=["analytics"])


class StreakResponse(BaseModel):
    """Learner daily speaking streak computed in user's configured timezone."""

    timezone: str
    current_streak_days: int
    longest_streak_days: int
    active_days: list[str]


class DailySpeakingItem(BaseModel):
    """Speaking time summary for one local date."""

    date: str
    speaking_seconds: float
    turn_count: int


class SpeakingTimeResponse(BaseModel):
    """Aggregate speaking time analytics."""

    total_speaking_seconds: float
    total_turns: int
    daily: list[DailySpeakingItem]


class PronunciationPoint(BaseModel):
    """Single pronunciation score entry."""

    turn_id: str
    language: str
    overall_score: float
    created_at: datetime


class PronunciationAnalyticsResponse(BaseModel):
    """Pronunciation score trends and top flagged words."""

    average_score: float
    sample_count: int
    top_flagged_words: list[str]
    recent: list[PronunciationPoint]


def _resolve_tz(tz_name: str) -> ZoneInfo:
    try:
        return ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        return ZoneInfo("UTC")


def _to_local_date(dt_utc: datetime, tz: ZoneInfo) -> date:
    aware = dt_utc if dt_utc.tzinfo is not None else dt_utc.replace(tzinfo=UTC)
    return aware.astimezone(tz).date()


def compute_streaks(active_dates: list[date], *, today_local: date) -> tuple[int, int]:
    """Compute `(current_streak_days, longest_streak_days)` from unique local dates."""
    if not active_dates:
        return 0, 0
    unique = sorted(set(active_dates))

    longest = 1
    run = 1
    for idx in range(1, len(unique)):
        if unique[idx] == unique[idx - 1] + timedelta(days=1):
            run += 1
            longest = max(longest, run)
        else:
            run = 1

    date_set = set(unique)
    cursor = today_local if today_local in date_set else (today_local - timedelta(days=1))
    current = 0
    while cursor in date_set:
        current += 1
        cursor -= timedelta(days=1)
    return current, longest


@router.get("/api/analytics/streak", response_model=StreakResponse)
async def get_streak(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> StreakResponse:
    """Compute current and longest speaking streaks in the user's configured timezone."""
    settings_row = db.get(UserSettings, user.id)
    tz_name = settings_row.timezone if settings_row is not None else "UTC"
    tz = _resolve_tz(tz_name)
    today_local = datetime.now(UTC).astimezone(tz).date()

    turn_dates = db.exec(select(MessageTurn.created_at).where(MessageTurn.user_id == user.id)).all()
    local_dates = [_to_local_date(dt, tz) for dt in turn_dates]
    current, longest = compute_streaks(local_dates, today_local=today_local)
    active_strs = sorted({d.isoformat() for d in local_dates})
    return StreakResponse(
        timezone=tz.key,
        current_streak_days=current,
        longest_streak_days=longest,
        active_days=active_strs,
    )


@router.get("/api/analytics/speaking-time", response_model=SpeakingTimeResponse)
async def get_speaking_time(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SpeakingTimeResponse:
    """Return total and daily speaking seconds + turn counts."""
    settings_row = db.get(UserSettings, user.id)
    tz = _resolve_tz(settings_row.timezone if settings_row is not None else "UTC")
    turns = db.exec(select(MessageTurn).where(MessageTurn.user_id == user.id)).all()

    by_day: dict[str, tuple[float, int]] = defaultdict(lambda: (0.0, 0))
    total_sec = 0.0
    for t in turns:
        day_str = _to_local_date(t.created_at, tz).isoformat()
        prev_sec, prev_cnt = by_day[day_str]
        sec = float(t.duration_sec or 0.0)
        by_day[day_str] = (prev_sec + sec, prev_cnt + 1)
        total_sec += sec

    daily = [
        DailySpeakingItem(date=day, speaking_seconds=round(vals[0], 1), turn_count=vals[1])
        for day, vals in sorted(by_day.items())
    ]
    return SpeakingTimeResponse(
        total_speaking_seconds=round(total_sec, 1),
        total_turns=len(turns),
        daily=daily,
    )


@router.get("/api/analytics/pronunciation", response_model=PronunciationAnalyticsResponse)
async def get_pronunciation_analytics(
    language: str | None = Query(default=None),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> PronunciationAnalyticsResponse:
    """Return pronunciation confidence score trend and most frequently flagged words."""
    stmt = select(PronunciationScore).where(PronunciationScore.user_id == user.id)
    if language:
        stmt = stmt.where(PronunciationScore.language == language.lower())
    rows = db.exec(stmt.order_by(PronunciationScore.created_at.desc())).all()  # type: ignore[attr-defined]

    if not rows:
        return PronunciationAnalyticsResponse(average_score=0.0, sample_count=0, top_flagged_words=[], recent=[])

    word_counts: Counter[str] = Counter()
    for row in rows:
        for word in json.loads(row.flagged_words_json):
            if isinstance(word, str) and word.strip():
                word_counts[word.strip().lower()] += 1

    avg = round(sum(r.overall_score for r in rows) / len(rows), 1)
    recent = [
        PronunciationPoint(
            turn_id=r.turn_id,
            language=r.language,
            overall_score=r.overall_score,
            created_at=r.created_at,
        )
        for r in rows[:20]
    ]
    return PronunciationAnalyticsResponse(
        average_score=avg,
        sample_count=len(rows),
        top_flagged_words=[w for w, _ in word_counts.most_common(10)],
        recent=recent,
    )


@router.get("/api/analytics/insights", response_model=CoachingInsightsResponse)
async def get_coaching_insights(
    language: str | None = Query(default=None),
    days: int = Query(default=30, ge=1, le=365),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CoachingInsightsResponse:
    """Return composite quality score, grammar weaknesses, flagged words, and coaching recommendations."""
    return compute_coaching_insights(db, user_id=user.id, language=language, days=days)
