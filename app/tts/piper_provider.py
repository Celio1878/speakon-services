"""MIT standalone Piper binary CPU TTS provider (German primary + zero-VRAM fallback)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from app.core.config import Settings, get_settings
from app.core.resilience import CircuitBreaker, run_with_resilience
from app.tts.audio_utils import raw_pcm16_to_wav_bytes
from app.tts.base import AudioChunk
from scripts.check_models import PIPER_VOICES


class PiperTTSProvider:
    """Invoke the archived MIT standalone `piper` binary on CPU."""

    def __init__(self, settings: Settings | None = None, timeout_sec: float = 20.0) -> None:
        self._settings = settings or get_settings()
        self._timeout_sec = timeout_sec
        self._breaker = CircuitBreaker("tts:piper")

    @property
    def binary_path(self) -> Path:
        """Return expected path to extracted MIT piper binary."""
        return self._settings.data_dir / "bin" / "piper" / "piper"

    def resolve_voice_model(self, language: str) -> Path:
        """Locate cached rhasspy/piper-voices ONNX model in SPEAKON_HF_HOME."""
        lang = language.lower()
        rel_path = PIPER_VOICES.get(lang, PIPER_VOICES["en"])
        snapshots_root = self._settings.hf_home / "hub" / "models--rhasspy--piper-voices" / "snapshots"
        if snapshots_root.is_dir():
            for snap in sorted(snapshots_root.iterdir(), reverse=True):
                candidate = snap / rel_path
                if candidate.is_file():
                    return candidate
        raise FileNotFoundError(f"Piper ONNX voice for '{lang}' not found under {snapshots_root}")

    @staticmethod
    def _voice_sample_rate(onnx_path: Path) -> int:
        config_path = Path(f"{onnx_path}.json")
        if config_path.is_file():
            data = json.loads(config_path.read_text(encoding="utf-8"))
            audio_cfg = data.get("audio", {})
            rate = audio_cfg.get("sample_rate")
            if isinstance(rate, int) and rate > 0:
                return rate
        return 22050

    async def synthesize(
        self,
        text: str,
        *,
        language: str,
        voice: str | None = None,
        speed: float = 1.0,
    ) -> AudioChunk:
        """Synthesize text via standalone MIT piper binary and resample to 24 kHz WAV."""
        piper_bin = self.binary_path
        if not piper_bin.is_file():
            raise FileNotFoundError(
                f"MIT piper binary not found at {piper_bin}; run scripts/check_models.py --download"
            )
        onnx_path = self.resolve_voice_model(language)
        source_rate = self._voice_sample_rate(onnx_path)
        length_scale = max(0.5, min(2.0, 1.0 / max(0.5, speed)))
        voice_label = voice or onnx_path.stem

        async def _op() -> bytes:
            proc = await asyncio.create_subprocess_exec(
                str(piper_bin),
                "--model",
                str(onnx_path),
                "--length_scale",
                f"{length_scale:.2f}",
                "--output-raw",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate((text.strip() + "\n").encode("utf-8"))
            if proc.returncode != 0 or not stdout:
                raise RuntimeError(f"piper exited {proc.returncode}: {stderr.decode('utf-8', errors='replace')[:200]}")
            return stdout

        raw_pcm = await run_with_resilience(_op, breaker=self._breaker, timeout_sec=self._timeout_sec, max_attempts=1)
        wav_bytes = raw_pcm16_to_wav_bytes(raw_pcm, source_rate=source_rate, target_rate=24000)
        return AudioChunk(wav_bytes=wav_bytes, sample_rate=24000, voice=voice_label, provider="piper", text=text)
