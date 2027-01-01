"""Typer CLI entry point for SpeakOn Services."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Literal

import segno
import typer
import uvicorn
from sqlmodel import Session, select

from app.cli.backup import create_backup, hold_server_lock, restore_backup
from app.cli.doctor import main as run_doctor
from app.core.config import get_settings
from app.core.db import create_db_engine, init_db
from app.db.models import User, UserSettings
from app.mandarin.offline_pack import build_mandarin_pack
from app.mandarin.seeder import seed_mandarin_curriculum, seed_mandarin_datasets
from app.pairing.router import create_pairing_challenge
from app.sessions.seeds import seed_roleplays

cli = typer.Typer(name="speakon", help="SpeakOn local-first orchestrator CLI.", no_args_is_help=True)


@cli.command()
def doctor(
    skip_docker_gpu: bool = typer.Option(False, "--skip-docker-gpu", help="Skip Docker CUDA container test."),
) -> None:
    """Verify local toolchain, CUDA, Ollama model tags, and Hugging Face cache."""
    exit_code = run_doctor(skip_docker_gpu=skip_docker_gpu)
    raise typer.Exit(code=exit_code)


@cli.command()
def serve(
    lan: bool = typer.Option(False, "--lan", help="Bind 0.0.0.0 for paired mobile LAN access."),
    port: int | None = typer.Option(None, "--port", help="Override HTTP listen port."),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload for development."),
) -> None:
    """Start the FastAPI orchestrator."""
    settings = get_settings()
    listen_port = port or settings.port
    bind_host = "0.0.0.0" if lan else settings.host
    if lan:
        typer.echo("LAN mode enabled (0.0.0.0): non-loopback requests require paired-device auth.")

    missing_ai = [pkg for pkg in ("kokoro", "torch", "av") if importlib.util.find_spec(pkg) is None]
    if missing_ai:
        typer.secho(
            f"WARNING: Missing AI extra packages ({', '.join(missing_ai)}). "
            "Multi-voice Kokoro TTS is inactive and will fall back to single-voice Piper CPU. "
            "Run: uv sync --extra ai --extra dev && uv run --no-sync speakon serve",
            fg=typer.colors.YELLOW,
            err=True,
        )

    with hold_server_lock(settings.data_dir):
        uvicorn.run("app.main:app", host=bind_host, port=listen_port, reload=reload)


@cli.command()
def seed() -> None:
    """Idempotently seed Tier 1 and Tier 2 roleplay presets and Mandarin Studio curriculum."""
    settings = get_settings()
    engine = create_db_engine(settings)
    init_db(engine)
    with Session(engine) as db:
        inserted = seed_roleplays(db)
        mandarin_counts = seed_mandarin_curriculum(db)
    typer.echo(f"Seeded {inserted} roleplay presets and Mandarin curriculum: {mandarin_counts}.")


@cli.command("seed-mandarin")
def seed_mandarin(
    datasets_dir: Path = typer.Option(Path("./datasets"), "--datasets-dir", help="Downloaded datasets folder."),
) -> None:
    """Seed Mandarin curriculum YAML plus downloaded open-source datasets into SQLite."""
    settings = get_settings()
    engine = create_db_engine(settings)
    init_db(engine)
    with Session(engine) as db:
        curr = seed_mandarin_curriculum(db)
        ds = seed_mandarin_datasets(db, datasets_dir)
    typer.echo(f"Mandarin curriculum: {curr}")
    typer.echo(f"Mandarin datasets: {ds}")


@cli.command("build-pack")
def build_pack(
    tier: Literal["starter", "full"] = typer.Option("starter", "--tier", help="Pack tier: starter (HSK 1-2) or full."),
    output: Path | None = typer.Option(None, "--output", help="Optional destination SQLite pack path."),
) -> None:
    """Export standalone checksummed SQLite pack for offline Web/Mobile use."""
    import json

    settings = get_settings()
    engine = create_db_engine(settings)
    init_db(engine)
    with Session(engine) as db:
        seed_mandarin_curriculum(db)
    target = output or (
        settings.data_dir / "mandarin_packs" / ("starter_hsk12.sqlite" if tier == "starter" else "full_mandarin.sqlite")
    )
    manifest = build_mandarin_pack(engine, target, tier=tier)
    typer.echo(json.dumps(manifest, indent=2, ensure_ascii=False))


@cli.command()
def backup(
    output: Path | None = typer.Option(None, "--output", help="Optional destination backup SQLite file path."),
) -> None:
    """Create a crash-safe SQLite backup with integrity_check and SHA-256 manifest."""
    settings = get_settings()
    dst_db, manifest = create_backup(settings, output_path=output)
    typer.echo(f"Backup created: {dst_db}")
    typer.echo(f"Manifest written: {manifest}")


@cli.command()
def restore(backup_file: Path = typer.Argument(..., help="Path to SQLite backup file to restore.")) -> None:
    """Verify checksum/integrity and restore SQLite backup while server is stopped."""
    settings = get_settings()
    target = restore_backup(settings, backup_file)
    typer.echo(f"Restored database cleanly to {target}")


@cli.command()
def storage(
    clean_cache: bool = typer.Option(False, "--clean-cache", help="Clear cached TTS WAV files."),
    sweep_orphans: bool = typer.Option(False, "--sweep-orphans", help="Remove orphaned WAV files."),
) -> None:
    """Inspect or clean local SpeakOn audio and TTS cache storage."""
    from app.storage.service import clear_tts_cache, sweep_orphaned_audio
    from app.tts.cache import TTSDiskCache

    settings = get_settings()
    if clean_cache:
        res = clear_tts_cache(settings.data_dir)
        mb = res["bytes_freed"] / (1024 * 1024)
        typer.echo(f"Cleared TTS cache: {res['files_deleted']} files, {mb:.2f} MB freed")
    if sweep_orphans:
        engine = create_db_engine(settings)
        with Session(engine) as db:
            for user in db.exec(select(User)).all():
                res = sweep_orphaned_audio(db, user_id=user.id, data_dir=settings.data_dir)
                typer.echo(f"Swept orphans for {user.email}: {res['files_deleted']} files, {res['bytes_freed']} B")
    files, total = TTSDiskCache(settings.data_dir / "tts_cache").stats()
    typer.echo(f"TTS cache now: {files} files ({total / (1024 * 1024):.2f} MB)")


@cli.command()
def pair(
    email: str = typer.Option(..., "--email", help="Verified learner email owning the paired device."),
) -> None:
    """Generate a single-use QR pairing code in the terminal for SpeakOn Mobile."""
    settings = get_settings()
    engine = create_db_engine(settings)
    init_db(engine)
    norm_email = email.strip().lower()
    with Session(engine) as db:
        user = db.exec(select(User).where(User.email == norm_email)).first()
        if user is None:
            user = User(email=norm_email)
            db.add(user)
            db.flush()
            db.add(UserSettings(user_id=user.id))
            db.commit()
            db.refresh(user)
        challenge = create_pairing_challenge(db, settings, user=user)
    typer.echo(f"Server URL: {challenge.server_url}")
    typer.echo(f"Pairing Code: {challenge.code}")
    typer.echo(f"Pairing URI: {challenge.pairing_uri}")
    segno.make(challenge.pairing_uri, error="m").terminal(compact=True)


if __name__ == "__main__":
    cli()
