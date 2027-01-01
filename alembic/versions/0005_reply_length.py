"""Add reply_length preference column to user_settings.

Revision ID: 0005_reply_length
Revises: 0004_drill_items
Create Date: 2027-01-01
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from app.core.alembic_helpers import add_column_if_missing, drop_column_if_exists

revision: str = "0005_reply_length"
down_revision: str | Sequence[str] | None = "0004_drill_items"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    add_column_if_missing(
        "user_settings", sa.Column("reply_length", sa.String(length=16), nullable=False, server_default="natural")
    )


def downgrade() -> None:
    drop_column_if_exists("user_settings", "reply_length")
