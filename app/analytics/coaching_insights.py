"""Data-oriented coaching insights orchestrator."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlmodel import Session, select

from app.analytics.insights_agg import (
    aggregate_flagged_words,
    aggregate_grammar,
    aggregate_languages,
    aggregate_latency,
    build_recommendations,
    score_bucket,
)
from app.analytics.insights_models import CoachingInsightsResponse, CoachingRecommendation
from app.db.models import ConversationSession, GrammarCorrection, MessageTurn, PronunciationScore

__all__ = ["CoachingInsightsResponse", "compute_coaching_insights"]


def compute_coaching_insights(
    db: Session,
    *,
    user_id: str,
    language: str | None = None,
    days: int = 30,
) -> CoachingInsightsResponse:
    """Aggregate actionable coaching metrics across sessions, turns, corrections, and scores."""
    cutoff = datetime.now(UTC) - timedelta(days=days)
    all_sessions = db.exec(select(ConversationSession).where(ConversationSession.user_id == user_id)).all()
    sessions = [s for s in all_sessions if (not language or s.target_language == language.lower())]
    session_map = {s.id: s for s in sessions}
    all_turns = db.exec(
        select(MessageTurn).where(MessageTurn.user_id == user_id).order_by(MessageTurn.created_at.asc())  # type: ignore[attr-defined]
    ).all()
    turns = [
        t
        for t in all_turns
        if t.session_id in session_map
        and (t.created_at if t.created_at.tzinfo else t.created_at.replace(tzinfo=UTC)) >= cutoff
        and t.user_text.strip()
    ]
    if not turns:
        return CoachingInsightsResponse(
            quality_score=0.0,
            quality_delta=0.0,
            total_sessions=len(sessions),
            total_turns=0,
            voice_turn_ratio=0.0,
            avg_words_per_turn=0.0,
            error_free_turn_rate=0.0,
            recommendations=[
                CoachingRecommendation(
                    kind="streak",
                    priority=1,
                    title_key="startFirst",
                    target_language=language or "en",
                    focus_value="daily-life",
                    practice_topic="daily-life",
                )
            ],
        )

    turn_ids = {t.id for t in turns}
    corrections = [c for c in db.exec(select(GrammarCorrection)).all() if c.turn_id in turn_ids]
    scores = [
        p
        for p in db.exec(select(PronunciationScore).where(PronunciationScore.user_id == user_id)).all()
        if p.turn_id in turn_ids
    ]
    score_by_turn = {p.turn_id: p for p in scores}
    corr_turns = {c.turn_id for c in corrections}
    err_free_rate = round(((len(turns) - len(corr_turns)) / len(turns)) * 100.0, 1)
    voice_ratio = round((sum(1 for t in turns if t.user_audio_id) / len(turns)) * 100.0, 1)
    avg_words = round(sum(len(t.user_text.split()) for t in turns) / len(turns), 1)
    avg_pron = round(sum(p.overall_score for p in scores) / len(scores), 1) if scores else 75.0
    quality = score_bucket(avg_pron, err_free_rate, avg_words)
    mid = max(1, len(turns) // 2)
    h1, h2 = turns[:mid], turns[mid:]

    def _half(items: list[MessageTurn]) -> float:
        p = [score_by_turn[t.id].overall_score for t in items if t.id in score_by_turn]
        ef = ((len(items) - sum(1 for t in items if t.id in corr_turns)) / max(1, len(items))) * 100.0
        w = sum(len(t.user_text.split()) for t in items) / max(1, len(items))
        return score_bucket(sum(p) / len(p) if p else avg_pron, ef, w)

    gram_items = aggregate_grammar(corrections)
    flagged = aggregate_flagged_words(scores)
    lang_items = aggregate_languages(turns, session_map, score_by_turn)
    return CoachingInsightsResponse(
        quality_score=quality,
        quality_delta=round(_half(h2) - _half(h1), 1) if h2 else 0.0,
        total_sessions=len(sessions),
        total_turns=len(turns),
        voice_turn_ratio=voice_ratio,
        avg_words_per_turn=avg_words,
        error_free_turn_rate=err_free_rate,
        avg_latency_ms=aggregate_latency(turns),
        grammar_weaknesses=gram_items,
        flagged_words=flagged,
        languages=lang_items,
        recommendations=build_recommendations(language, lang_items, gram_items, flagged, avg_words),
    )
