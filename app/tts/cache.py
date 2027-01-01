"""Bounded LRU + TTL SHA-256 disk cache for synthesized WAV chunks."""

from __future__ import annotations

import hashlib
import os
import tempfile
import time
from pathlib import Path

DEFAULT_CACHE_MAX_BYTES = 150 * 1024 * 1024  # 150 MB
DEFAULT_CACHE_MAX_AGE_DAYS = 30


def _wav_entries(cache_dir: Path) -> list[Path]:
    if not cache_dir.is_dir():
        return []
    return [p for p in cache_dir.iterdir() if p.is_file() and p.suffix == ".wav" and not p.name.startswith(".tmp-")]


class TTSDiskCache:
    """Content-addressed WAV cache with legacy v1 purge, TTL expiry, and LRU byte cap."""

    def __init__(self, cache_dir: Path, *, max_bytes: int = DEFAULT_CACHE_MAX_BYTES, max_age_days: int = 30) -> None:
        self._cache_dir = cache_dir
        self._max_bytes = max_bytes
        self._max_age_days = max_age_days

    @staticmethod
    def key_for(*, text: str, language: str, voice: str, speed: float, provider: str = "v2") -> str:
        """Compute deterministic SHA-256 key namespaced by schema version and TTS provider."""
        payload = f"v2|{provider.lower()}|{language.lower()}|{voice}|{speed:.2f}|{text.strip()}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _path_for(self, key: str) -> Path:
        return self._cache_dir / f"v2-{key}.wav"

    def get(self, *, text: str, language: str, voice: str, speed: float, provider: str = "v2") -> bytes | None:
        """Return cached WAV bytes if present and refresh mtime for LRU ordering."""
        target = self._path_for(self.key_for(text=text, language=language, voice=voice, speed=speed, provider=provider))
        if target.is_file():
            try:
                os.utime(target, None)
            except OSError:
                pass
            return target.read_bytes()
        return None

    def put(
        self, *, text: str, language: str, voice: str, speed: float, wav_bytes: bytes, provider: str = "v2"
    ) -> None:
        """Persist WAV bytes atomically and enforce legacy purge, TTL, and LRU byte cap."""
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        target = self._path_for(self.key_for(text=text, language=language, voice=voice, speed=speed, provider=provider))
        fd, tmp_name = tempfile.mkstemp(dir=self._cache_dir, prefix=".tmp-", suffix=".wav")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(wav_bytes)
            os.replace(tmp_name, target)
        except Exception:
            Path(tmp_name).unlink(missing_ok=True)
            raise
        self.evict_if_needed()

    def evict_if_needed(self) -> tuple[int, int]:
        """Purge legacy v1 WAVs, entries past max_age_days, then oldest files above max_bytes."""
        cutoff = time.time() - (self._max_age_days * 86400)
        deleted, freed = 0, 0
        live: list[tuple[float, int, Path]] = []
        for entry in _wav_entries(self._cache_dir):
            try:
                st = entry.stat()
            except OSError:
                continue
            if not entry.name.startswith("v2-") or (self._max_age_days > 0 and st.st_mtime < cutoff):
                entry.unlink(missing_ok=True)
                deleted, freed = deleted + 1, freed + st.st_size
            else:
                live.append((st.st_mtime, st.st_size, entry))
        total_bytes = sum(size for _, size, _ in live)
        if total_bytes > self._max_bytes:
            for _, size, path in sorted(live, key=lambda item: item[0]):
                if total_bytes <= self._max_bytes:
                    break
                path.unlink(missing_ok=True)
                total_bytes -= size
                deleted, freed = deleted + 1, freed + size
        return deleted, freed

    def stats(self) -> tuple[int, int]:
        """Return (file_count, total_bytes) of WAV entries currently in the cache directory."""
        files = _wav_entries(self._cache_dir)
        return len(files), sum(p.stat().st_size for p in files)

    def clear(self) -> tuple[int, int]:
        """Delete all WAV entries from the cache directory and return (files_deleted, bytes_freed)."""
        deleted, freed = 0, 0
        for entry in _wav_entries(self._cache_dir):
            freed, deleted = freed + entry.stat().st_size, deleted + 1
            entry.unlink(missing_ok=True)
        return deleted, freed
