"""Add audio_retention_days column to user_settings.

Revision ID: 0006_audio_retention_days
Revises: 0005_reply_length
Create Date: 2027-01-01
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from app.core.alembic_helpers import add_column_if_missing, drop_column_if_exists

revision: str = "0006_audio_retention_days"
down_revision: str | Sequence[str] | None = "0005_reply_length"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    add_column_if_missing(
        "user_settings", sa.Column("audio_retention_days", sa.Integer(), nullable=False, server_default="0")
    )


def downgrade() -> None:
    drop_column_if_exists("user_settings", "audio_retention_days")
