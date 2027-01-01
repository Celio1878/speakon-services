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
from app.analytics.insights_models import CoachingInsightsResponse, CoachingRecommendation, SkillRubric
from app.analytics.rubric_metrics import (
    build_practice_heatmap,
    build_session_leaderboard,
    compute_five_axis_skills,
)
from app.db.models import (
    ConversationSession,
    DrillItem,
    GrammarCorrection,
    MessageTurn,
    PronunciationScore,
    UserSettings,
)

__all__ = ["CoachingInsightsResponse", "compute_coaching_insights"]


def _delta(cur: SkillRubric, prev: SkillRubric) -> SkillRubric:
    return SkillRubric(
        pronunciation=round(cur.pronunciation - prev.pronunciation, 1),
        grammar=round(cur.grammar - prev.grammar, 1),
        fluency=round(cur.fluency - prev.fluency, 1),
        vocabulary=round(cur.vocabulary - prev.vocabulary, 1),
        consistency=round(cur.consistency - prev.consistency, 1),
    )


def compute_coaching_insights(
    db: Session, *, user_id: str, language: str | None = None, days: int = 30
) -> CoachingInsightsResponse:
    """Aggregate actionable coaching metrics, 5-axis rubric, 12-week heatmap, and leaderboard."""
    cutoff = datetime.now(UTC) - timedelta(days=days)
    user_settings = db.get(UserSettings, user_id)
    tz_name = user_settings.timezone if user_settings else "UTC"
    all_sessions = db.exec(select(ConversationSession).where(ConversationSession.user_id == user_id)).all()
    sessions = [s for s in all_sessions if (not language or s.target_language == language.lower())]
    session_map = {s.id: s for s in sessions}
    all_turns = [
        t
        for t in db.exec(
            select(MessageTurn).where(MessageTurn.user_id == user_id).order_by(MessageTurn.created_at.asc())  # type: ignore[attr-defined]
        ).all()
        if t.session_id in session_map and t.user_text.strip()
    ]
    turns = [
        t for t in all_turns if (t.created_at if t.created_at.tzinfo else t.created_at.replace(tzinfo=UTC)) >= cutoff
    ]
    heatmap = build_practice_heatmap(all_turns, tz_name=tz_name, days=84)
    if not turns:
        return CoachingInsightsResponse(
            quality_score=0.0,
            quality_delta=0.0,
            total_sessions=len(sessions),
            total_turns=0,
            voice_turn_ratio=0.0,
            avg_words_per_turn=0.0,
            error_free_turn_rate=0.0,
            heatmap=heatmap,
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
    mastered = {
        (d.kind, d.item_key.lower())
        for d in db.exec(select(DrillItem).where(DrillItem.user_id == user_id, DrillItem.status == "mastered")).all()
    }
    err_free_rate = round(((len(turns) - len(corr_turns)) / len(turns)) * 100.0, 1)
    voice_ratio = round((sum(1 for t in turns if t.user_audio_id) / len(turns)) * 100.0, 1)
    avg_words = round(sum(len(t.user_text.split()) for t in turns) / len(turns), 1)
    avg_pron = round(sum(p.overall_score for p in scores) / len(scores), 1) if scores else 75.0
    active_days = len(
        {(t.created_at if t.created_at.tzinfo else t.created_at.replace(tzinfo=UTC)).date() for t in turns}
    )
    skills = compute_five_axis_skills(turns, corr_turns, score_by_turn, active_days=active_days, window_days=days)
    mid = max(1, len(turns) // 2)
    h1, h2 = turns[:mid], turns[mid:]
    s1 = compute_five_axis_skills(
        h1, corr_turns, score_by_turn, active_days=max(1, active_days // 2), window_days=max(1, days // 2)
    )
    s2 = (
        compute_five_axis_skills(
            h2,
            corr_turns,
            score_by_turn,
            active_days=max(1, active_days - active_days // 2),
            window_days=max(1, days // 2),
        )
        if h2
        else s1
    )
    gram_items, flagged = aggregate_grammar(corrections), aggregate_flagged_words(scores)
    lang_items = aggregate_languages(turns, session_map, score_by_turn)
    return CoachingInsightsResponse(
        quality_score=score_bucket(avg_pron, err_free_rate, avg_words),
        quality_delta=round(
            score_bucket(s2.pronunciation, s2.grammar, avg_words)
            - score_bucket(s1.pronunciation, s1.grammar, avg_words),
            1,
        )
        if h2
        else 0.0,
        total_sessions=len(sessions),
        total_turns=len(turns),
        voice_turn_ratio=voice_ratio,
        avg_words_per_turn=avg_words,
        error_free_turn_rate=err_free_rate,
        skills=skills,
        skill_deltas=_delta(s2, s1) if h2 else SkillRubric(),
        heatmap=heatmap,
        session_scores=build_session_leaderboard(sessions, all_turns, corr_turns, score_by_turn),
        avg_latency_ms=aggregate_latency(turns),
        grammar_weaknesses=gram_items,
        flagged_words=flagged,
        languages=lang_items,
        recommendations=build_recommendations(language, lang_items, gram_items, flagged, avg_words, mastered),
    )
