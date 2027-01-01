"""Add persisted drill_items table for mastery tracking.

Revision ID: 0004_drill_items
Revises: 0003_voice_conv_quality
Create Date: 2027-01-01
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0004_drill_items"
down_revision: str | Sequence[str] | None = "0003_voice_conv_quality"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "drill_items",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("kind", sa.String(length=24), nullable=False),
        sa.Column("language", sa.String(length=16), nullable=False),
        sa.Column("item_key", sa.String(length=120), nullable=False),
        sa.Column("label", sa.String(length=160), nullable=False),
        sa.Column("example_original", sa.String(), nullable=True),
        sa.Column("example_corrected", sa.String(), nullable=True),
        sa.Column("status", sa.String(length=24), nullable=False, server_default="focus"),
        sa.Column("practice_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("user_id", "kind", "language", "item_key", name="uq_drill_item_user_key"),
    )
    op.create_index("ix_drill_items_user_id", "drill_items", ["user_id"], unique=False)
    op.create_index("ix_drill_items_kind", "drill_items", ["kind"], unique=False)
    op.create_index("ix_drill_items_language", "drill_items", ["language"], unique=False)
    op.create_index("ix_drill_items_item_key", "drill_items", ["item_key"], unique=False)
    op.create_index("ix_drill_items_status", "drill_items", ["status"], unique=False)
    op.create_index("ix_drill_items_updated_at", "drill_items", ["updated_at"], unique=False)


def downgrade() -> None:
    op.drop_table("drill_items")
