"""Instant SQLite Post-Session Debrief scorecard and on-demand AI Coach takeaways."""

from __future__ import annotations

import json

from pydantic import BaseModel, Field
from sqlmodel import Session, select

from app.analytics.insights_models import SkillRubric
from app.analytics.rubric_metrics import compute_five_axis_skills, compute_vocab_diversity
from app.db.models import ConversationSession, GrammarCorrection, MessageTurn, PronunciationScore
from app.llm.base import ChatMessage, LLMProvider
from app.llm.prompts import LANGUAGE_LABELS, NATIVE_EXPLANATION_LABELS


class DebriefCorrection(BaseModel):
    original: str
    corrected: str
    explanation: str
    category: str


class SessionDebriefResponse(BaseModel):
    session_id: str
    title: str
    target_language: str
    cefr_level: str
    topic: str
    user_turns: int
    speaking_seconds: float
    session_score: float
    baseline_score: float
    vs_baseline_delta: float
    skills: SkillRubric
    unique_word_count: int
    vocab_diversity_pct: float
    corrections: list[DebriefCorrection] = Field(default_factory=list)
    flagged_words: list[str] = Field(default_factory=list)
    strongest_turn_text: str | None = None
    weakest_turn_text: str | None = None
    drill_sentence: str | None = None


class DebriefCoachResponse(BaseModel):
    strengths: list[str] = Field(default_factory=list)
    top_fixes: list[str] = Field(default_factory=list)
    next_challenge: str = ""


def _composite(r: SkillRubric) -> float:
    return round(r.pronunciation * 0.45 + r.grammar * 0.30 + r.fluency * 0.25, 1)


def compute_session_debrief(db: Session, *, conv: ConversationSession) -> SessionDebriefResponse:
    """Compute instant quantitative debrief comparing this session against user's prior baseline."""
    sess_turns = [
        t
        for t in db.exec(
            select(MessageTurn).where(MessageTurn.session_id == conv.id).order_by(MessageTurn.turn_index.asc())  # type: ignore[attr-defined]
        ).all()
        if t.user_text.strip()
    ]
    other_turns = [
        t
        for t in db.exec(select(MessageTurn).where(MessageTurn.user_id == conv.user_id)).all()
        if t.session_id != conv.id and t.user_text.strip()
    ]
    all_scores = {
        p.turn_id: p
        for p in db.exec(select(PronunciationScore).where(PronunciationScore.user_id == conv.user_id)).all()
    }
    sess_ids = {t.id for t in sess_turns}
    all_corrs = db.exec(select(GrammarCorrection)).all()
    sess_corrs = [c for c in all_corrs if c.turn_id in sess_ids]
    corr_turn_ids = {c.turn_id for c in all_corrs}

    skills = compute_five_axis_skills(sess_turns, corr_turn_ids, all_scores, active_days=1, window_days=1)
    sess_score = _composite(skills) if sess_turns else 0.0
    base_skills = compute_five_axis_skills(other_turns, corr_turn_ids, all_scores, active_days=1, window_days=1)
    base_score = _composite(base_skills) if other_turns else sess_score
    unique_w, vocab_pct = compute_vocab_diversity(sess_turns)
    flagged = sorted(
        {
            str(w).strip().lower()
            for t in sess_turns
            if t.id in all_scores
            for w in json.loads(all_scores[t.id].flagged_words_json or "[]")
            if str(w).strip()
        }
    )[:10]
    scored_turns = [(t, all_scores[t.id].overall_score) for t in sess_turns if t.id in all_scores]
    strongest = (
        max(scored_turns, key=lambda x: x[1])[0].user_text
        if scored_turns
        else (max(sess_turns, key=lambda t: len(t.user_text)).user_text if sess_turns else None)
    )
    weakest = min(scored_turns, key=lambda x: x[1])[0].user_text if scored_turns else None
    drill = sess_corrs[0].corrected if sess_corrs else (flagged[0] if flagged else None)
    return SessionDebriefResponse(
        session_id=conv.id,
        title=conv.title,
        target_language=conv.target_language,
        cefr_level=conv.cefr_level,
        topic=conv.topic,
        user_turns=len(sess_turns),
        speaking_seconds=round(sum(t.duration_sec or 0.0 for t in sess_turns), 1),
        session_score=sess_score,
        baseline_score=base_score,
        vs_baseline_delta=round(sess_score - base_score, 1),
        skills=skills,
        unique_word_count=unique_w,
        vocab_diversity_pct=vocab_pct,
        corrections=[
            DebriefCorrection(
                original=c.original, corrected=c.corrected, explanation=c.explanation, category=c.category
            )
            for c in sess_corrs[:8]
        ],
        flagged_words=flagged,
        strongest_turn_text=strongest,
        weakest_turn_text=weakest,
        drill_sentence=drill,
    )


async def generate_debrief_coach_note(
    db: Session, *, conv: ConversationSession, llm: LLMProvider, model_override: str | None = None
) -> DebriefCoachResponse:
    """Ask Ollama for 3 concise qualitative coaching takeaways based on this session's debrief."""
    debrief = compute_session_debrief(db, conv=conv)
    lang_label = LANGUAGE_LABELS.get(conv.target_language.lower(), conv.target_language)
    native_label = NATIVE_EXPLANATION_LABELS.get(conv.native_language, "English")
    summary = (
        f"Session {debrief.title} ({lang_label} {debrief.cefr_level}), score {debrief.session_score}, "
        f"turns {debrief.user_turns}, mistakes {len(debrief.corrections)}, "
        f"flagged words: {', '.join(debrief.flagged_words)}."
    )
    msgs = [
        ChatMessage(
            role="system",
            content=(
                f"You are SpeakOn Coach. Write concise, encouraging JSON matching DebriefCoachResponse "
                f"in {native_label}: 2-3 strengths, 2-3 top_fixes, and 1 short next_challenge."
            ),
        ),
        ChatMessage(role="user", content=summary),
    ]
    return await llm.chat_json(
        msgs, DebriefCoachResponse, model=model_override or conv.model_name, think=False, num_predict=300
    )
