"""Atomic SHA-256 disk cache for synthesized WAV chunks."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path


class TTSDiskCache:
    """Content-addressed WAV cache preventing duplicate TTS inference."""

    def __init__(self, cache_dir: Path) -> None:
        self._cache_dir = cache_dir

    @staticmethod
    def key_for(*, text: str, language: str, voice: str, speed: float, provider: str = "v2") -> str:
        """Compute deterministic SHA-256 key namespaced by schema version and TTS provider."""
        payload = f"v2|{provider.lower()}|{language.lower()}|{voice}|{speed:.2f}|{text.strip()}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _path_for(self, key: str) -> Path:
        return self._cache_dir / f"{key}.wav"

    def get(
        self,
        *,
        text: str,
        language: str,
        voice: str,
        speed: float,
        provider: str = "v2",
    ) -> bytes | None:
        """Return cached WAV bytes if present, else None."""
        target = self._path_for(self.key_for(text=text, language=language, voice=voice, speed=speed, provider=provider))
        if target.is_file():
            return target.read_bytes()
        return None

    def put(
        self,
        *,
        text: str,
        language: str,
        voice: str,
        speed: float,
        wav_bytes: bytes,
        provider: str = "v2",
    ) -> None:
        """Persist WAV bytes atomically via temp file + os.replace."""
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
