"""Pydantic response schemas for data-oriented coaching insights."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SkillRubric(BaseModel):
    pronunciation: float = 0.0
    grammar: float = 0.0
    fluency: float = 0.0
    vocabulary: float = 0.0
    consistency: float = 0.0


class HeatmapDay(BaseModel):
    date: str
    turns: int = 0
    speaking_seconds: float = 0.0
    intensity: int = 0


class SessionScoreSummary(BaseModel):
    session_id: str
    title: str
    language: str
    cefr_level: str
    topic: str
    turns: int
    avg_pronunciation: float
    error_free_rate: float
    avg_words_per_turn: float
    quality_score: float
    updated_at: str


class GrammarCategoryInsight(BaseModel):
    category: str
    count: int
    latest_original: str
    latest_corrected: str
    latest_explanation: str


class FlaggedWordInsight(BaseModel):
    word: str
    count: int
    avg_confidence: float
    language: str


class LanguageProgressItem(BaseModel):
    language: str
    sessions: int
    turns: int
    speaking_seconds: float
    avg_pronunciation: float
    avg_words_per_turn: float
    latest_cefr: str


class CoachingRecommendation(BaseModel):
    kind: Literal["grammar", "pronunciation", "fluency", "streak"]
    priority: int
    title_key: str
    target_language: str
    focus_value: str
    practice_topic: str
    practice_sentence: str | None = None


class CoachingInsightsResponse(BaseModel):
    quality_score: float
    quality_delta: float
    total_sessions: int
    total_turns: int
    voice_turn_ratio: float
    avg_words_per_turn: float
    error_free_turn_rate: float
    skills: SkillRubric = Field(default_factory=SkillRubric)
    skill_deltas: SkillRubric = Field(default_factory=SkillRubric)
    heatmap: list[HeatmapDay] = Field(default_factory=list)
    session_scores: list[SessionScoreSummary] = Field(default_factory=list)
    avg_latency_ms: dict[str, float] = Field(default_factory=dict)
    grammar_weaknesses: list[GrammarCategoryInsight] = Field(default_factory=list)
    flagged_words: list[FlaggedWordInsight] = Field(default_factory=list)
    languages: list[LanguageProgressItem] = Field(default_factory=list)
    recommendations: list[CoachingRecommendation] = Field(default_factory=list)
