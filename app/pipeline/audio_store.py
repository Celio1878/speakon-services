"""Owner-scoped local audio storage with strict UUID validation and HTTP Range support."""

from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Iterable
from pathlib import Path
from uuid import UUID

_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)


def validate_uuid(value: str) -> str:
    """Validate canonical UUID string to prevent path traversal."""
    if not _UUID_RE.match(value):
        raise ValueError("Invalid audio identifier")
    return str(UUID(value))


def parse_byte_range(range_header: str, total_size: int) -> tuple[int, int]:
    """Parse an HTTP `Range: bytes=start-end` header into inclusive `(start, end)` offsets."""
    if not range_header.startswith("bytes="):
        raise ValueError("Only bytes Range headers are supported")
    spec = range_header[6:].strip()
    if "," in spec or "-" not in spec:
        raise ValueError("Invalid Range specification")
    start_str, end_str = spec.split("-", 1)
    if total_size <= 0:
        raise ValueError("Empty resource")

    if not start_str and end_str:
        suffix_len = int(end_str)
        if suffix_len <= 0:
            raise ValueError("Invalid suffix range")
        start = max(0, total_size - suffix_len)
        return start, total_size - 1

    start = int(start_str)
    end = int(end_str) if end_str else total_size - 1
    if start < 0 or start >= total_size or end < start:
        raise ValueError("Requested range not satisfiable")
    return start, min(end, total_size - 1)


class LocalAudioStore:
    """Persist user and tutor WAV artifacts under `{data_dir}/audio/{user_id}/{audio_id}.wav`."""

    def __init__(self, data_dir: Path) -> None:
        self._root = (data_dir / "audio").resolve()

    def save_audio(self, *, user_id: str, audio_id: str, audio_bytes: bytes) -> Path:
        """Atomically save audio bytes under the owning user's directory."""
        safe_id = validate_uuid(audio_id)
        user_dir = (self._root / user_id).resolve()
        user_dir.mkdir(parents=True, exist_ok=True)
        target = user_dir / f"{safe_id}.wav"

        fd, tmp_name = tempfile.mkstemp(dir=user_dir, prefix=".tmp-", suffix=".wav")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(audio_bytes)
            if os.name == "posix":
                try:
                    os.chmod(tmp_name, 0o600)
                except OSError:
                    pass
            os.replace(tmp_name, target)
        except Exception:
            Path(tmp_name).unlink(missing_ok=True)
            raise
        return target

    def resolve_owned_audio(self, *, user_id: str, audio_id: str) -> Path | None:
        """Return audio file path only if valid UUID and owned by user_id."""
        try:
            safe_id = validate_uuid(audio_id)
        except ValueError:
            return None
        candidate = (self._root / user_id / f"{safe_id}.wav").resolve()
        user_dir = (self._root / user_id).resolve()
        if not str(candidate).startswith(f"{user_dir}{os.sep}"):
            return None
        return candidate if candidate.is_file() else None

    def delete_audio(self, *, user_id: str, audio_id: str) -> int:
        """Delete a single owner-scoped WAV file and return freed bytes (0 if absent)."""
        target = self.resolve_owned_audio(user_id=user_id, audio_id=audio_id)
        if target is None:
            return 0
        size = target.stat().st_size
        target.unlink(missing_ok=True)
        return size

    def delete_many(self, *, user_id: str, audio_ids: Iterable[str]) -> tuple[int, int]:
        """Delete multiple owner-scoped WAV files, returning (files_deleted, bytes_freed)."""
        files_deleted = 0
        bytes_freed = 0
        for audio_id in audio_ids:
            freed = self.delete_audio(user_id=user_id, audio_id=audio_id)
            if freed > 0:
                files_deleted += 1
                bytes_freed += freed
        return files_deleted, bytes_freed
