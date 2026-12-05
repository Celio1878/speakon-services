"""SQLModel relational schema for Mandarin Studio (characters, curriculum, FSRS, AI cache)."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Column, ForeignKey, String, UniqueConstraint
from sqlmodel import Field, SQLModel

from app.db.models import new_uuid, utc_now


class HanziCharacter(SQLModel, table=True):
    """Single Chinese character with stroke geometry, medians, radical, and HSK metadata."""

    __tablename__ = "hanzi_characters"

    char: str = Field(primary_key=True, max_length=8)
    traditional: str | None = Field(default=None, max_length=8, index=True)
    pinyin: str = Field(default="", max_length=120)
    pinyin_numeric: str = Field(default="", max_length=120)
    definition: str = Field(default="")
    radical: str = Field(default="", max_length=8, index=True)
    stroke_count: int = Field(default=0, index=True)
    hsk_level: int | None = Field(default=None, index=True)
    decomposition: str = Field(default="？", max_length=64)
    etymology_json: str = Field(default="{}")
    strokes_svg_json: str = Field(default="[]")
    medians_json: str = Field(default="[]")
    resampled_medians_json: str = Field(default="[]")


class DictionaryEntry(SQLModel, table=True):
    """Unified CC-CEDICT + HSK 1-6 vocabulary entry for offline & server lookup."""

    __tablename__ = "mandarin_dictionary_entries"

    id: str = Field(default_factory=new_uuid, primary_key=True)
    simplified: str = Field(index=True, max_length=64)
    traditional: str = Field(index=True, max_length=64)
    pinyin_numeric: str = Field(default="", max_length=255)
    pinyin_marked: str = Field(default="", max_length=255, index=True)
    definitions_json: str = Field(default="[]")
    hsk_level: int | None = Field(default=None, index=True)
    pos_json: str = Field(default="[]")
    frequency_rank: int | None = Field(default=None, index=True)


class RadicalComponent(SQLModel, table=True):
    """Kangxi semantic radical guide with bilingual EN/PT-BR explanations."""

    __tablename__ = "radical_components"

    radical: str = Field(primary_key=True, max_length=8)
    kangxi_number: int = Field(index=True)
    pinyin: str = Field(default="", max_length=32)
    meaning_en: str = Field(max_length=160)
    meaning_pt: str = Field(max_length=160)
    stroke_count: int = Field(default=1)
    example_chars_json: str = Field(default="[]")


class GrammarRule(SQLModel, table=True):
    """Curated bilingual HSK 1-6 Mandarin grammar pattern rulebook."""

    __tablename__ = "grammar_rules"

    id: str = Field(primary_key=True, max_length=120)
    hsk_level: int = Field(default=1, index=True)
    category: str = Field(default="syntax", max_length=64, index=True)
    title_en: str = Field(max_length=200)
    title_pt: str = Field(max_length=200)
    pattern: str = Field(max_length=255)
    explanation_en: str
    explanation_pt: str
    examples_json: str = Field(default="[]")
    common_mistakes_json: str = Field(default="[]")


class GradedPassage(SQLModel, table=True):
    """Curated or AI-generated HSK-constrained Mandarin reading passage."""

    __tablename__ = "graded_passages"

    id: str = Field(default_factory=new_uuid, primary_key=True)
    user_id: str | None = Field(
        default=None,
        sa_column=Column(String, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=True),
    )
    hsk_level: int = Field(default=1, index=True)
    topic: str = Field(default="daily life", max_length=120)
    title_zh: str = Field(max_length=200)
    title_en: str = Field(max_length=200)
    title_pt: str = Field(max_length=200)
    content_simplified: str
    content_traditional: str = Field(default="")
    sentences_json: str = Field(default="[]")
    vocab_coverage_pct: float = Field(default=100.0)
    out_of_level_ratio: float = Field(default=0.0)
    is_generated: bool = Field(default=False, index=True)
    created_at: datetime = Field(default_factory=utc_now, index=True)


class NuancePair(SQLModel, table=True):
    """Confusable Mandarin synonym / register comparison cached globally or per user."""

    __tablename__ = "nuance_pairs"

    id: str = Field(default_factory=new_uuid, primary_key=True, max_length=120)
    user_id: str | None = Field(
        default=None,
        sa_column=Column(String, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=True),
    )
    words_json: str = Field(default="[]")
    hsk_level: int = Field(default=2, index=True)
    summary_en: str = Field(default="")
    summary_pt: str = Field(default="")
    register_notes_en: str = Field(default="")
    register_notes_pt: str = Field(default="")
    examples_json: str = Field(default="[]")
    payload_json: str = Field(default="{}")
    created_at: datetime = Field(default_factory=utc_now, index=True)


class MandarinStudyItem(SQLModel, table=True):
    """Materialized FSRS study card state derived by replaying append-only FSRSReviewLogs."""

    __tablename__ = "mandarin_study_items"
    __table_args__ = (UniqueConstraint("user_id", "item_type", "target_key", name="uq_mandarin_study_item"),)

    id: str = Field(default_factory=new_uuid, primary_key=True)
    user_id: str = Field(
        sa_column=Column(String, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    )
    item_type: str = Field(max_length=32, index=True)
    target_key: str = Field(max_length=120, index=True)
    hsk_level: int = Field(default=1, index=True)
    card_state_json: str = Field(default="{}")
    due_at: datetime = Field(default_factory=utc_now, index=True)
    stability: float | None = Field(default=None)
    difficulty: float | None = Field(default=None)
    reps: int = Field(default=0)
    lapses: int = Field(default=0)
    state: str = Field(default="new", max_length=24, index=True)
    updated_at: datetime = Field(default_factory=utc_now, index=True)


class FSRSReviewLog(SQLModel, table=True):
    """Append-only FSRS review log keyed by client UUID for idempotent delta sync."""

    __tablename__ = "fsrs_review_logs"

    id: str = Field(default_factory=new_uuid, primary_key=True)
    user_id: str = Field(
        sa_column=Column(String, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    )
    study_item_id: str = Field(
        sa_column=Column(String, ForeignKey("mandarin_study_items.id", ondelete="CASCADE"), index=True, nullable=False)
    )
    rating: int = Field(default=3)
    review_duration_ms: int = Field(default=0)
    reviewed_at: datetime = Field(default_factory=utc_now, index=True)
    synced_at: datetime = Field(default_factory=utc_now)


class WritingAttempt(SQLModel, table=True):
    """Guided/blind-recall stroke practice attempt keyed by client UUID."""

    __tablename__ = "writing_attempts"

    id: str = Field(default_factory=new_uuid, primary_key=True)
    user_id: str = Field(
        sa_column=Column(String, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    )
    char: str = Field(max_length=8, index=True)
    mode: str = Field(default="guided", max_length=24)
    accuracy_score: float = Field(default=100.0)
    mistakes_count: int = Field(default=0)
    strokes_completed: int = Field(default=0)
    duration_ms: int = Field(default=0)
    created_at: datetime = Field(default_factory=utc_now, index=True)


class CompositionFeedback(SQLModel, table=True):
    """Cached Ollama Mandarin Composition Coach feedback row."""

    __tablename__ = "composition_feedbacks"

    id: str = Field(default_factory=new_uuid, primary_key=True)
    user_id: str = Field(
        sa_column=Column(String, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    )
    input_hash: str = Field(index=True, max_length=64)
    original_text: str
    native_lang: str = Field(default="pt-BR", max_length=16)
    hsk_level: int = Field(default=2)
    model_name: str = Field(default="", max_length=120)
    result_json: str = Field(default="{}")
    created_at: datetime = Field(default_factory=utc_now, index=True)


class SentenceAnalysisCache(SQLModel, table=True):
    """Cached Sentence Dissector and dynamic Nuance Comparator JSON responses."""

    __tablename__ = "sentence_analysis_cache"
    __table_args__ = (UniqueConstraint("user_id", "cache_key", name="uq_sentence_analysis_cache_key"),)

    id: str = Field(default_factory=new_uuid, primary_key=True)
    user_id: str = Field(
        sa_column=Column(String, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    )
    cache_key: str = Field(index=True, max_length=128)
    kind: str = Field(default="dissect", max_length=32, index=True)
    input_text: str
    native_lang: str = Field(default="pt-BR", max_length=16)
    model_name: str = Field(default="", max_length=120)
    result_json: str = Field(default="{}")
    created_at: datetime = Field(default_factory=utc_now, index=True)
