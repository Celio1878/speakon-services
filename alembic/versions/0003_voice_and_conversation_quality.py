"""Voice quality and conversation coaching columns.

Revision ID: 0003_voice_conv_quality
Revises: 0002_phase5_mandarin_studio
Create Date: 2027-01-01
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0003_voice_conv_quality"
down_revision: str | Sequence[str] | None = "0002_phase5_mandarin_studio"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("message_turns") as batch_op:
        batch_op.add_column(sa.Column("pronunciation_feedback_json", sa.String(), nullable=True))
        batch_op.add_column(
            sa.Column("suggested_followups_json", sa.String(), nullable=False, server_default="[]")
        )
    with op.batch_alter_table("user_settings") as batch_op:
        batch_op.add_column(
            sa.Column("voice_preferences_json", sa.String(), nullable=False, server_default="{}")
        )
        batch_op.add_column(
            sa.Column("vad_patience", sa.String(length=16), nullable=False, server_default="natural")
        )
        batch_op.add_column(
            sa.Column("stt_model_size", sa.String(length=16), nullable=False, server_default="small")
        )


def downgrade() -> None:
    with op.batch_alter_table("user_settings") as batch_op:
        batch_op.drop_column("stt_model_size")
        batch_op.drop_column("vad_patience")
        batch_op.drop_column("voice_preferences_json")
    with op.batch_alter_table("message_turns") as batch_op:
        batch_op.drop_column("suggested_followups_json")
        batch_op.drop_column("pronunciation_feedback_json")
