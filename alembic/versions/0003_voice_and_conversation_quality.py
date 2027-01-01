"""Voice quality and conversation coaching columns.

Revision ID: 0003_voice_conv_quality
Revises: 0002_phase5_mandarin_studio
Create Date: 2027-01-01
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from app.core.alembic_helpers import add_column_if_missing, drop_column_if_exists

revision: str = "0003_voice_conv_quality"
down_revision: str | Sequence[str] | None = "0002_phase5_mandarin_studio"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    add_column_if_missing("message_turns", sa.Column("pronunciation_feedback_json", sa.String(), nullable=True))
    add_column_if_missing(
        "message_turns", sa.Column("suggested_followups_json", sa.String(), nullable=False, server_default="[]")
    )
    add_column_if_missing(
        "user_settings", sa.Column("voice_preferences_json", sa.String(), nullable=False, server_default="{}")
    )
    add_column_if_missing(
        "user_settings", sa.Column("vad_patience", sa.String(length=16), nullable=False, server_default="natural")
    )
    add_column_if_missing(
        "user_settings", sa.Column("stt_model_size", sa.String(length=16), nullable=False, server_default="small")
    )


def downgrade() -> None:
    drop_column_if_exists("user_settings", "stt_model_size")
    drop_column_if_exists("user_settings", "vad_patience")
    drop_column_if_exists("user_settings", "voice_preferences_json")
    drop_column_if_exists("message_turns", "suggested_followups_json")
    drop_column_if_exists("message_turns", "pronunciation_feedback_json")
