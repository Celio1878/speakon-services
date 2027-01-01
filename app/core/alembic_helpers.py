"""Pure schema-inspection helpers making Alembic migrations safe alongside init_db()."""

from __future__ import annotations

from typing import Any

import sqlalchemy as sa

from alembic import op


def has_table(table_name: str) -> bool:
    """Return True if table_name exists in the active online database."""
    if op.get_context().as_sql:
        return False
    return table_name in sa.inspect(op.get_bind()).get_table_names()


def has_column(table_name: str, column_name: str) -> bool:
    """Return True if column_name exists on table_name in the active online database."""
    if op.get_context().as_sql or not has_table(table_name):
        return False
    return any(col["name"] == column_name for col in sa.inspect(op.get_bind()).get_columns(table_name))


def has_index(table_name: str, index_name: str) -> bool:
    """Return True if index_name exists on table_name in the active online database."""
    if op.get_context().as_sql or not has_table(table_name):
        return False
    return any(idx["name"] == index_name for idx in sa.inspect(op.get_bind()).get_indexes(table_name))


def add_column_if_missing(table_name: str, column: sa.Column[Any]) -> None:
    """Add column via batch_alter_table only when absent from table_name."""
    if not has_column(table_name, str(column.name)):
        with op.batch_alter_table(table_name) as batch_op:
            batch_op.add_column(column)


def drop_column_if_exists(table_name: str, column_name: str) -> None:
    """Drop column via batch_alter_table only when present on table_name."""
    if has_column(table_name, column_name):
        with op.batch_alter_table(table_name) as batch_op:
            batch_op.drop_column(column_name)


def create_index_if_missing(index_name: str, table_name: str, columns: list[str], *, unique: bool = False) -> None:
    """Create index only when absent on table_name."""
    if not has_index(table_name, index_name):
        op.create_index(index_name, table_name, columns, unique=unique)
