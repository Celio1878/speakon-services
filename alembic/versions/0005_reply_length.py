"""Add reply_length preference column to user_settings.

Revision ID: 0005_reply_length
Revises: 0004_drill_items
Create Date: 2027-01-01
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0005_reply_length"
down_revision: str | Sequence[str] | None = "0004_drill_items"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("user_settings") as batch_op:
        batch_op.add_column(sa.Column("reply_length", sa.String(length=16), nullable=False, server_default="natural"))


def downgrade() -> None:
    with op.batch_alter_table("user_settings") as batch_op:
        batch_op.drop_column("reply_length")
