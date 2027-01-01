"""Regression tests ensuring Alembic migrations stay idempotent alongside init_db()."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from alembic.config import Config
from sqlmodel import Session

from alembic import command
from app.core.config import Settings, get_settings
from app.core.db import create_db_engine, init_db
from app.mandarin.seeder import seed_mandarin_curriculum
from app.sessions.seeds import seed_roleplays

ROOT = Path(__file__).resolve().parent.parent
HEAD_REV = "0006_audio_retention_days"


def _make_config() -> Config:
    return Config(str(ROOT / "alembic.ini"))


def _alembic_version(db_path: Path) -> str:
    with sqlite3.connect(db_path) as con:
        row = con.execute("SELECT version_num FROM alembic_version").fetchone()
    return str(row[0]) if row else ""


def test_alembic_upgrade_head_on_fresh_db_and_seed(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    db_path = tmp_path / "fresh.db"
    url = f"sqlite:///{db_path}"
    monkeypatch.setenv("SPEAKON_DATABASE_URL", url)
    get_settings.cache_clear()
    try:
        command.upgrade(_make_config(), "head")
        assert _alembic_version(db_path) == HEAD_REV
        engine = create_db_engine(Settings(database_url=url, data_dir=tmp_path))
        with Session(engine) as db:
            inserted = seed_roleplays(db)
            counts = seed_mandarin_curriculum(db)
        assert inserted > 0
        assert counts["radicals"] > 0
    finally:
        get_settings.cache_clear()


def test_alembic_upgrade_head_on_init_db_bootstrapped_db(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    db_path = tmp_path / "bootstrapped.db"
    url = f"sqlite:///{db_path}"
    monkeypatch.setenv("SPEAKON_DATABASE_URL", url)
    get_settings.cache_clear()
    try:
        engine = create_db_engine(Settings(database_url=url, data_dir=tmp_path))
        init_db(engine)
        command.upgrade(_make_config(), "head")
        assert _alembic_version(db_path) == HEAD_REV
    finally:
        get_settings.cache_clear()


def test_alembic_upgrade_head_from_stale_0004_with_existing_columns(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    db_path = tmp_path / "stale.db"
    url = f"sqlite:///{db_path}"
    monkeypatch.setenv("SPEAKON_DATABASE_URL", url)
    get_settings.cache_clear()
    try:
        engine = create_db_engine(Settings(database_url=url, data_dir=tmp_path))
        init_db(engine)
        command.stamp(_make_config(), "0004_drill_items")
        command.upgrade(_make_config(), "head")
        assert _alembic_version(db_path) == HEAD_REV
    finally:
        get_settings.cache_clear()
