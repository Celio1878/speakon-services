"""Phase 5 Mandarin Studio schema migration.

Revision ID: 0002_phase5_mandarin_studio
Revises: 0001_phase2_initial
Create Date: 2026-12-04
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0002_phase5_mandarin_studio"
down_revision: str | Sequence[str] | None = "0001_phase2_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "hanzi_characters",
        sa.Column("char", sa.String(length=8), nullable=False),
        sa.Column("traditional", sa.String(length=8), nullable=True),
        sa.Column("pinyin", sa.String(length=120), nullable=False),
        sa.Column("pinyin_numeric", sa.String(length=120), nullable=False),
        sa.Column("definition", sa.String(), nullable=False),
        sa.Column("radical", sa.String(length=8), nullable=False),
        sa.Column("stroke_count", sa.Integer(), nullable=False),
        sa.Column("hsk_level", sa.Integer(), nullable=True),
        sa.Column("decomposition", sa.String(length=64), nullable=False),
        sa.Column("etymology_json", sa.String(), nullable=False),
        sa.Column("strokes_svg_json", sa.String(), nullable=False),
        sa.Column("medians_json", sa.String(), nullable=False),
        sa.Column("resampled_medians_json", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("char"),
        if_not_exists=True,
    )
    op.create_index(
        "ix_hanzi_characters_traditional", "hanzi_characters", ["traditional"], unique=False, if_not_exists=True
    )
    op.create_index("ix_hanzi_characters_radical", "hanzi_characters", ["radical"], unique=False, if_not_exists=True)
    op.create_index(
        "ix_hanzi_characters_stroke_count", "hanzi_characters", ["stroke_count"], unique=False, if_not_exists=True
    )
    op.create_index(
        "ix_hanzi_characters_hsk_level", "hanzi_characters", ["hsk_level"], unique=False, if_not_exists=True
    )

    op.create_table(
        "mandarin_dictionary_entries",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("simplified", sa.String(length=64), nullable=False),
        sa.Column("traditional", sa.String(length=64), nullable=False),
        sa.Column("pinyin_numeric", sa.String(length=255), nullable=False),
        sa.Column("pinyin_marked", sa.String(length=255), nullable=False),
        sa.Column("definitions_json", sa.String(), nullable=False),
        sa.Column("hsk_level", sa.Integer(), nullable=True),
        sa.Column("pos_json", sa.String(), nullable=False),
        sa.Column("frequency_rank", sa.Integer(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        if_not_exists=True,
    )
    op.create_index(
        "ix_mandarin_dictionary_entries_simplified",
        "mandarin_dictionary_entries",
        ["simplified"],
        unique=False,
        if_not_exists=True,
    )
    op.create_index(
        "ix_mandarin_dictionary_entries_traditional",
        "mandarin_dictionary_entries",
        ["traditional"],
        unique=False,
        if_not_exists=True,
    )
    op.create_index(
        "ix_mandarin_dictionary_entries_pinyin_marked",
        "mandarin_dictionary_entries",
        ["pinyin_marked"],
        unique=False,
        if_not_exists=True,
    )
    op.create_index(
        "ix_mandarin_dictionary_entries_hsk_level",
        "mandarin_dictionary_entries",
        ["hsk_level"],
        unique=False,
        if_not_exists=True,
    )
    op.create_index(
        "ix_mandarin_dictionary_entries_frequency_rank",
        "mandarin_dictionary_entries",
        ["frequency_rank"],
        unique=False,
        if_not_exists=True,
    )

    op.create_table(
        "radical_components",
        sa.Column("radical", sa.String(length=8), nullable=False),
        sa.Column("kangxi_number", sa.Integer(), nullable=False),
        sa.Column("pinyin", sa.String(length=32), nullable=False),
        sa.Column("meaning_en", sa.String(length=160), nullable=False),
        sa.Column("meaning_pt", sa.String(length=160), nullable=False),
        sa.Column("stroke_count", sa.Integer(), nullable=False),
        sa.Column("example_chars_json", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("radical"),
        if_not_exists=True,
    )
    op.create_index(
        "ix_radical_components_kangxi_number", "radical_components", ["kangxi_number"], unique=False, if_not_exists=True
    )

    op.create_table(
        "grammar_rules",
        sa.Column("id", sa.String(length=120), nullable=False),
        sa.Column("hsk_level", sa.Integer(), nullable=False),
        sa.Column("category", sa.String(length=64), nullable=False),
        sa.Column("title_en", sa.String(length=200), nullable=False),
        sa.Column("title_pt", sa.String(length=200), nullable=False),
        sa.Column("pattern", sa.String(length=255), nullable=False),
        sa.Column("explanation_en", sa.String(), nullable=False),
        sa.Column("explanation_pt", sa.String(), nullable=False),
        sa.Column("examples_json", sa.String(), nullable=False),
        sa.Column("common_mistakes_json", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        if_not_exists=True,
    )
    op.create_index("ix_grammar_rules_hsk_level", "grammar_rules", ["hsk_level"], unique=False, if_not_exists=True)
    op.create_index("ix_grammar_rules_category", "grammar_rules", ["category"], unique=False, if_not_exists=True)

    op.create_table(
        "graded_passages",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=True),
        sa.Column("hsk_level", sa.Integer(), nullable=False),
        sa.Column("topic", sa.String(length=120), nullable=False),
        sa.Column("title_zh", sa.String(length=200), nullable=False),
        sa.Column("title_en", sa.String(length=200), nullable=False),
        sa.Column("title_pt", sa.String(length=200), nullable=False),
        sa.Column("content_simplified", sa.String(), nullable=False),
        sa.Column("content_traditional", sa.String(), nullable=False),
        sa.Column("sentences_json", sa.String(), nullable=False),
        sa.Column("vocab_coverage_pct", sa.Float(), nullable=False),
        sa.Column("out_of_level_ratio", sa.Float(), nullable=False),
        sa.Column("is_generated", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        if_not_exists=True,
    )
    op.create_index("ix_graded_passages_user_id", "graded_passages", ["user_id"], unique=False, if_not_exists=True)
    op.create_index("ix_graded_passages_hsk_level", "graded_passages", ["hsk_level"], unique=False, if_not_exists=True)
    op.create_index(
        "ix_graded_passages_is_generated", "graded_passages", ["is_generated"], unique=False, if_not_exists=True
    )
    op.create_index(
        "ix_graded_passages_created_at", "graded_passages", ["created_at"], unique=False, if_not_exists=True
    )

    op.create_table(
        "nuance_pairs",
        sa.Column("id", sa.String(length=120), nullable=False),
        sa.Column("user_id", sa.String(), nullable=True),
        sa.Column("words_json", sa.String(), nullable=False),
        sa.Column("hsk_level", sa.Integer(), nullable=False),
        sa.Column("summary_en", sa.String(), nullable=False),
        sa.Column("summary_pt", sa.String(), nullable=False),
        sa.Column("register_notes_en", sa.String(), nullable=False),
        sa.Column("register_notes_pt", sa.String(), nullable=False),
        sa.Column("examples_json", sa.String(), nullable=False),
        sa.Column("payload_json", sa.String(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        if_not_exists=True,
    )
    op.create_index("ix_nuance_pairs_user_id", "nuance_pairs", ["user_id"], unique=False, if_not_exists=True)
    op.create_index("ix_nuance_pairs_hsk_level", "nuance_pairs", ["hsk_level"], unique=False, if_not_exists=True)
    op.create_index("ix_nuance_pairs_created_at", "nuance_pairs", ["created_at"], unique=False, if_not_exists=True)

    op.create_table(
        "mandarin_study_items",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("item_type", sa.String(length=32), nullable=False),
        sa.Column("target_key", sa.String(length=120), nullable=False),
        sa.Column("hsk_level", sa.Integer(), nullable=False),
        sa.Column("card_state_json", sa.String(), nullable=False),
        sa.Column("due_at", sa.DateTime(), nullable=False),
        sa.Column("stability", sa.Float(), nullable=True),
        sa.Column("difficulty", sa.Float(), nullable=True),
        sa.Column("reps", sa.Integer(), nullable=False),
        sa.Column("lapses", sa.Integer(), nullable=False),
        sa.Column("state", sa.String(length=24), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("user_id", "item_type", "target_key", name="uq_mandarin_study_item"),
        if_not_exists=True,
    )
    op.create_index(
        "ix_mandarin_study_items_user_id", "mandarin_study_items", ["user_id"], unique=False, if_not_exists=True
    )
    op.create_index(
        "ix_mandarin_study_items_item_type", "mandarin_study_items", ["item_type"], unique=False, if_not_exists=True
    )
    op.create_index(
        "ix_mandarin_study_items_target_key", "mandarin_study_items", ["target_key"], unique=False, if_not_exists=True
    )
    op.create_index(
        "ix_mandarin_study_items_hsk_level", "mandarin_study_items", ["hsk_level"], unique=False, if_not_exists=True
    )
    op.create_index(
        "ix_mandarin_study_items_due_at", "mandarin_study_items", ["due_at"], unique=False, if_not_exists=True
    )
    op.create_index(
        "ix_mandarin_study_items_state", "mandarin_study_items", ["state"], unique=False, if_not_exists=True
    )
    op.create_index(
        "ix_mandarin_study_items_updated_at", "mandarin_study_items", ["updated_at"], unique=False, if_not_exists=True
    )

    op.create_table(
        "fsrs_review_logs",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("study_item_id", sa.String(), nullable=False),
        sa.Column("rating", sa.Integer(), nullable=False),
        sa.Column("review_duration_ms", sa.Integer(), nullable=False),
        sa.Column("reviewed_at", sa.DateTime(), nullable=False),
        sa.Column("synced_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["study_item_id"], ["mandarin_study_items.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        if_not_exists=True,
    )
    op.create_index("ix_fsrs_review_logs_user_id", "fsrs_review_logs", ["user_id"], unique=False, if_not_exists=True)
    op.create_index(
        "ix_fsrs_review_logs_study_item_id", "fsrs_review_logs", ["study_item_id"], unique=False, if_not_exists=True
    )
    op.create_index(
        "ix_fsrs_review_logs_reviewed_at", "fsrs_review_logs", ["reviewed_at"], unique=False, if_not_exists=True
    )

    op.create_table(
        "writing_attempts",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("char", sa.String(length=8), nullable=False),
        sa.Column("mode", sa.String(length=24), nullable=False),
        sa.Column("accuracy_score", sa.Float(), nullable=False),
        sa.Column("mistakes_count", sa.Integer(), nullable=False),
        sa.Column("strokes_completed", sa.Integer(), nullable=False),
        sa.Column("duration_ms", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        if_not_exists=True,
    )
    op.create_index("ix_writing_attempts_user_id", "writing_attempts", ["user_id"], unique=False, if_not_exists=True)
    op.create_index("ix_writing_attempts_char", "writing_attempts", ["char"], unique=False, if_not_exists=True)
    op.create_index(
        "ix_writing_attempts_created_at", "writing_attempts", ["created_at"], unique=False, if_not_exists=True
    )

    op.create_table(
        "composition_feedbacks",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("input_hash", sa.String(length=64), nullable=False),
        sa.Column("original_text", sa.String(), nullable=False),
        sa.Column("native_lang", sa.String(length=16), nullable=False),
        sa.Column("hsk_level", sa.Integer(), nullable=False),
        sa.Column("model_name", sa.String(length=120), nullable=False),
        sa.Column("result_json", sa.String(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        if_not_exists=True,
    )
    op.create_index(
        "ix_composition_feedbacks_user_id", "composition_feedbacks", ["user_id"], unique=False, if_not_exists=True
    )
    op.create_index(
        "ix_composition_feedbacks_input_hash", "composition_feedbacks", ["input_hash"], unique=False, if_not_exists=True
    )
    op.create_index(
        "ix_composition_feedbacks_created_at", "composition_feedbacks", ["created_at"], unique=False, if_not_exists=True
    )

    op.create_table(
        "sentence_analysis_cache",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("cache_key", sa.String(length=128), nullable=False),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("input_text", sa.String(), nullable=False),
        sa.Column("native_lang", sa.String(length=16), nullable=False),
        sa.Column("model_name", sa.String(length=120), nullable=False),
        sa.Column("result_json", sa.String(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("user_id", "cache_key", name="uq_sentence_analysis_cache_key"),
        if_not_exists=True,
    )
    op.create_index(
        "ix_sentence_analysis_cache_user_id", "sentence_analysis_cache", ["user_id"], unique=False, if_not_exists=True
    )
    op.create_index(
        "ix_sentence_analysis_cache_cache_key",
        "sentence_analysis_cache",
        ["cache_key"],
        unique=False,
        if_not_exists=True,
    )
    op.create_index(
        "ix_sentence_analysis_cache_kind", "sentence_analysis_cache", ["kind"], unique=False, if_not_exists=True
    )
    op.create_index(
        "ix_sentence_analysis_cache_created_at",
        "sentence_analysis_cache",
        ["created_at"],
        unique=False,
        if_not_exists=True,
    )


def downgrade() -> None:
    op.drop_table("sentence_analysis_cache")
    op.drop_table("composition_feedbacks")
    op.drop_table("writing_attempts")
    op.drop_table("fsrs_review_logs")
    op.drop_table("mandarin_study_items")
    op.drop_table("nuance_pairs")
    op.drop_table("graded_passages")
    op.drop_table("grammar_rules")
    op.drop_table("radical_components")
    op.drop_table("mandarin_dictionary_entries")
    op.drop_table("hanzi_characters")
