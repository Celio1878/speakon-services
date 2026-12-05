"""Crash-safe SQLite WAL backup/restore utilities and server process lock management."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from app.core.config import Settings


def resolve_sqlite_db_path(settings: Settings) -> Path:
    """Resolve the local SQLite database file path from settings."""
    url = settings.effective_database_url
    if not url.startswith("sqlite:///"):
        raise RuntimeError("Backup/restore CLI only supports local sqlite:/// databases")
    return Path(url.removeprefix("sqlite:///")).resolve()


def server_lock_path(data_dir: Path) -> Path:
    """Return path to the server PID lock file."""
    return data_dir / "server.lock"


def is_server_running(data_dir: Path) -> bool:
    """Return True if server.lock holds an active OS process ID."""
    lock_file = server_lock_path(data_dir)
    if not lock_file.is_file():
        return False
    try:
        pid = int(lock_file.read_text(encoding="utf-8").strip())
        if pid <= 0:
            return False
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False


@contextmanager
def hold_server_lock(data_dir: Path) -> Iterator[Path]:
    """Acquire exclusive PID server.lock for `speakon serve`."""
    data_dir.mkdir(parents=True, exist_ok=True)
    lock_file = server_lock_path(data_dir)
    if is_server_running(data_dir):
        raise RuntimeError(f"Another SpeakOn server instance is already running ({lock_file})")
    lock_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
    try:
        yield lock_file
    finally:
        lock_file.unlink(missing_ok=True)


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_sqlite_file_integrity(db_path: Path) -> None:
    """Run PRAGMA integrity_check on a SQLite file and raise on corruption."""
    conn = sqlite3.connect(str(db_path))
    try:
        res = conn.execute("PRAGMA integrity_check").fetchone()
        if not res or str(res[0]).lower() != "ok":
            raise RuntimeError(f"SQLite integrity check failed for {db_path}: {res}")
    finally:
        conn.close()


def create_backup(settings: Settings, output_path: Path | None = None) -> tuple[Path, Path]:
    """Create an online SQLite backup, verify integrity, and write a SHA-256 manifest."""
    src_db = resolve_sqlite_db_path(settings)
    if not src_db.is_file():
        raise FileNotFoundError(f"Database file not found at {src_db}")

    backups_dir = settings.data_dir / "backups"
    backups_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    dst_db = (output_path or (backups_dir / f"speakon-backup-{stamp}.db")).resolve()
    dst_db.parent.mkdir(parents=True, exist_ok=True)

    src_conn = sqlite3.connect(str(src_db), timeout=5.0)
    dst_conn = sqlite3.connect(str(dst_db))
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()

    check_sqlite_file_integrity(dst_db)
    digest = compute_sha256(dst_db)
    manifest_path = Path(f"{dst_db}.manifest.json")
    manifest = {
        "file": dst_db.name,
        "sha256": digest,
        "integrity": "ok",
        "created_at": datetime.now(UTC).isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if os.name == "posix":
        for artifact in (dst_db, manifest_path):
            try:
                os.chmod(artifact, 0o600)
            except OSError:
                pass
    return dst_db, manifest_path


def restore_backup(settings: Settings, backup_path: Path) -> Path:
    """Verify backup manifest SHA-256 + integrity and atomically replace DB while server stopped."""
    if is_server_running(settings.data_dir):
        raise RuntimeError("Refusing restore while SpeakOn server is running (stop server first)")

    resolved_backup = backup_path.resolve()
    if not resolved_backup.is_file():
        raise FileNotFoundError(f"Backup file not found: {resolved_backup}")

    manifest_path = Path(f"{resolved_backup}.manifest.json")
    if not manifest_path.is_file():
        raise RuntimeError(f"Backup manifest missing: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_sha = str(manifest.get("sha256", "")).lower()
    actual_sha = compute_sha256(resolved_backup)
    if not expected_sha or actual_sha != expected_sha:
        raise RuntimeError("Backup SHA-256 verification failed")

    check_sqlite_file_integrity(resolved_backup)

    target_db = resolve_sqlite_db_path(settings)
    target_db.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target_db.parent, prefix=".restore-", suffix=".db")
    try:
        with os.fdopen(fd, "wb") as dst_handle, resolved_backup.open("rb") as src_handle:
            while chunk := src_handle.read(65536):
                dst_handle.write(chunk)
        os.replace(tmp_name, target_db)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise

    for sidecar in ("-wal", "-shm"):
        Path(f"{target_db}{sidecar}").unlink(missing_ok=True)
    return target_db
