"""Verify committed openapi.json stays in sync with FastAPI."""

from scripts.export_openapi import SCHEMA_PATH, render_schema


def test_openapi_schema_in_sync() -> None:
    assert SCHEMA_PATH.exists(), "openapi.json must be committed"
    assert SCHEMA_PATH.read_text(encoding="utf-8") == render_schema()
