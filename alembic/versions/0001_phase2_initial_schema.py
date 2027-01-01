"""Phase 2 initial SpeakOn schema.

Revision ID: 0001_phase2_initial
Revises:
Create Date: 2026-12-04
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0001_phase2_initial"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("email", sa.String(length=320), nullable=False),
        sa.Column("display_name", sa.String(length=120), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        if_not_exists=True,
    )
    op.create_index("ix_users_email", "users", ["email"], unique=True, if_not_exists=True)

    op.create_table(
        "email_otp_codes",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("email", sa.String(length=320), nullable=False),
        sa.Column("salt", sa.String(length=64), nullable=False),
        sa.Column("code_hash", sa.String(length=128), nullable=False),
        sa.Column("expires_at", sa.DateTime(), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("max_attempts", sa.Integer(), nullable=False),
        sa.Column("consumed_at", sa.DateTime(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        if_not_exists=True,
    )
    op.create_index("ix_email_otp_codes_email", "email_otp_codes", ["email"], unique=False, if_not_exists=True)

    op.create_table(
        "roleplay_presets",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("slug", sa.String(length=120), nullable=False),
        sa.Column("language", sa.String(length=16), nullable=False),
        sa.Column("tier", sa.Integer(), nullable=False),
        sa.Column("cefr_level", sa.String(length=8), nullable=False),
        sa.Column("topic", sa.String(length=64), nullable=False),
        sa.Column("title", sa.String(length=160), nullable=False),
        sa.Column("description", sa.String(length=500), nullable=False),
        sa.Column("system_directive", sa.String(length=1000), nullable=False),
        sa.Column("starter_prompt", sa.String(length=500), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        if_not_exists=True,
    )
    op.create_index("ix_roleplay_presets_slug", "roleplay_presets", ["slug"], unique=True, if_not_exists=True)
    op.create_index("ix_roleplay_presets_language", "roleplay_presets", ["language"], unique=False, if_not_exists=True)
    op.create_index(
        "ix_roleplay_presets_cefr_level", "roleplay_presets", ["cefr_level"], unique=False, if_not_exists=True
    )
    op.create_index("ix_roleplay_presets_topic", "roleplay_presets", ["topic"], unique=False, if_not_exists=True)

    op.create_table(
        "auth_identities",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("provider", sa.String(length=32), nullable=False),
        sa.Column("subject", sa.String(length=255), nullable=False),
        sa.Column("email", sa.String(length=320), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("provider", "subject", name="uq_auth_provider_subject"),
        if_not_exists=True,
    )
    op.create_index("ix_auth_identities_user_id", "auth_identities", ["user_id"], unique=False, if_not_exists=True)

    op.create_table(
        "auth_sessions",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("family_id", sa.String(), nullable=False),
        sa.Column("device_id", sa.String(), nullable=True),
        sa.Column("access_token_hash", sa.String(length=128), nullable=False),
        sa.Column("refresh_token_hash", sa.String(length=128), nullable=False),
        sa.Column("access_expires_at", sa.DateTime(), nullable=False),
        sa.Column("refresh_expires_at", sa.DateTime(), nullable=False),
        sa.Column("revoked_at", sa.DateTime(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        if_not_exists=True,
    )
    op.create_index("ix_auth_sessions_user_id", "auth_sessions", ["user_id"], unique=False, if_not_exists=True)
    op.create_index("ix_auth_sessions_family_id", "auth_sessions", ["family_id"], unique=False, if_not_exists=True)
    op.create_index("ix_auth_sessions_device_id", "auth_sessions", ["device_id"], unique=False, if_not_exists=True)
    op.create_index(
        "ix_auth_sessions_access_token_hash", "auth_sessions", ["access_token_hash"], unique=True, if_not_exists=True
    )
    op.create_index(
        "ix_auth_sessions_refresh_token_hash", "auth_sessions", ["refresh_token_hash"], unique=True, if_not_exists=True
    )

    op.create_table(
        "paired_devices",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("secret_hash", sa.String(length=128), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(), nullable=True),
        sa.Column("revoked_at", sa.DateTime(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        if_not_exists=True,
    )
    op.create_index("ix_paired_devices_user_id", "paired_devices", ["user_id"], unique=False, if_not_exists=True)

    op.create_table(
        "pairing_codes",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("code_hash", sa.String(length=128), nullable=False),
        sa.Column("expires_at", sa.DateTime(), nullable=False),
        sa.Column("consumed_at", sa.DateTime(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        if_not_exists=True,
    )
    op.create_index("ix_pairing_codes_user_id", "pairing_codes", ["user_id"], unique=False, if_not_exists=True)
    op.create_index("ix_pairing_codes_code_hash", "pairing_codes", ["code_hash"], unique=True, if_not_exists=True)

    op.create_table(
        "user_settings",
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("native_lang", sa.String(length=16), nullable=False),
        sa.Column("target_lang", sa.String(length=16), nullable=False),
        sa.Column("pinyin_mode", sa.String(length=24), nullable=False),
        sa.Column("script", sa.String(length=24), nullable=False),
        sa.Column("tts_speed", sa.Float(), nullable=False),
        sa.Column("hands_free", sa.Boolean(), nullable=False),
        sa.Column("timezone", sa.String(length=64), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("user_id"),
        if_not_exists=True,
    )

    op.create_table(
        "conversation_sessions",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("target_language", sa.String(length=16), nullable=False),
        sa.Column("native_language", sa.String(length=16), nullable=False),
        sa.Column("cefr_level", sa.String(length=8), nullable=False),
        sa.Column("topic", sa.String(length=120), nullable=False),
        sa.Column("roleplay_preset_id", sa.String(length=64), nullable=True),
        sa.Column("model_name", sa.String(length=120), nullable=True),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        if_not_exists=True,
    )
    op.create_index(
        "ix_conversation_sessions_user_id", "conversation_sessions", ["user_id"], unique=False, if_not_exists=True
    )

    op.create_table(
        "message_turns",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("turn_index", sa.Integer(), nullable=False),
        sa.Column("user_text", sa.Text(), nullable=False),
        sa.Column("assistant_reply", sa.Text(), nullable=False),
        sa.Column("translation", sa.Text(), nullable=False),
        sa.Column("pinyin", sa.Text(), nullable=True),
        sa.Column("hanzi", sa.Text(), nullable=True),
        sa.Column("user_audio_id", sa.String(length=64), nullable=True),
        sa.Column("assistant_audio_ids_json", sa.Text(), nullable=False),
        sa.Column("latency_json", sa.Text(), nullable=False),
        sa.Column("duration_sec", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["conversation_sessions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        if_not_exists=True,
    )
    op.create_index("ix_message_turns_session_id", "message_turns", ["session_id"], unique=False, if_not_exists=True)
    op.create_index("ix_message_turns_user_id", "message_turns", ["user_id"], unique=False, if_not_exists=True)
    op.create_index("ix_message_turns_created_at", "message_turns", ["created_at"], unique=False, if_not_exists=True)

    op.create_table(
        "grammar_corrections",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("turn_id", sa.String(), nullable=False),
        sa.Column("original", sa.Text(), nullable=False),
        sa.Column("corrected", sa.Text(), nullable=False),
        sa.Column("explanation", sa.Text(), nullable=False),
        sa.Column("category", sa.String(length=64), nullable=False),
        sa.ForeignKeyConstraint(["turn_id"], ["message_turns.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        if_not_exists=True,
    )
    op.create_index(
        "ix_grammar_corrections_turn_id", "grammar_corrections", ["turn_id"], unique=False, if_not_exists=True
    )

    op.create_table(
        "pronunciation_scores",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("turn_id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("language", sa.String(length=16), nullable=False),
        sa.Column("overall_score", sa.Float(), nullable=False),
        sa.Column("flagged_words_json", sa.Text(), nullable=False),
        sa.Column("words_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["turn_id"], ["message_turns.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        if_not_exists=True,
    )
    op.create_index(
        "ix_pronunciation_scores_turn_id", "pronunciation_scores", ["turn_id"], unique=False, if_not_exists=True
    )
    op.create_index(
        "ix_pronunciation_scores_user_id", "pronunciation_scores", ["user_id"], unique=False, if_not_exists=True
    )
    op.create_index(
        "ix_pronunciation_scores_language", "pronunciation_scores", ["language"], unique=False, if_not_exists=True
    )
    op.create_index(
        "ix_pronunciation_scores_created_at", "pronunciation_scores", ["created_at"], unique=False, if_not_exists=True
    )


def downgrade() -> None:
    for table in [
        "pronunciation_scores",
        "grammar_corrections",
        "message_turns",
        "conversation_sessions",
        "user_settings",
        "pairing_codes",
        "paired_devices",
        "auth_sessions",
        "auth_identities",
        "roleplay_presets",
        "email_otp_codes",
        "users",
    ]:
        op.drop_table(table)
