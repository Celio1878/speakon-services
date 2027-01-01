"""Silero VAD CPU streaming detector with adaptive patience presets."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.vad.base import VADEvent
from app.vad.patience import VadPatiencePreset, compute_effective_silence_ms, normalize_patience_preset


class SileroVADProvider:
    """Zero-VRAM CPU Silero VAD turn detector with adaptive silence patience."""

    SAMPLE_RATE = 16000
    FRAME_SAMPLES = 512

    def __init__(
        self,
        *,
        threshold: float = 0.5,
        min_silence_duration_ms: int | None = None,
        patience: VadPatiencePreset = "natural",
    ) -> None:
        self._threshold = threshold
        self._fixed_silence_ms = min_silence_duration_ms
        self._patience = normalize_patience_preset(patience)
        self._model: Any | None = None
        self._iterator: Any | None = None
        self._in_speech = False
        self._spoken_samples = 0
        self._silence_samples = 0
        self._samples_seen = 0

    def set_patience(self, patience: str) -> None:
        """Update patience preset dynamically between turns."""
        self._patience = normalize_patience_preset(patience)
        self._fixed_silence_ms = None

    def _ensure_loaded(self) -> None:
        if self._iterator is not None:
            return
        import torch
        from silero_vad import VADIterator, load_silero_vad

        torch.set_num_threads(1)
        self._model = load_silero_vad(onnx=False)
        initial_silence = self._fixed_silence_ms if self._fixed_silence_ms is not None else 320
        self._iterator = VADIterator(
            self._model,
            threshold=self._threshold,
            sampling_rate=self.SAMPLE_RATE,
            min_silence_duration_ms=initial_silence,
        )

    def preload(self) -> None:
        """Warm up Silero VAD weights on CPU."""
        self._ensure_loaded()

    def reset(self) -> None:
        """Reset streaming state for a new audio turn."""
        if self._iterator is not None:
            self._iterator.reset_states()
        self._in_speech = False
        self._spoken_samples = 0
        self._silence_samples = 0
        self._samples_seen = 0

    def process_frame(self, frame_16k: np.ndarray) -> VADEvent | None:
        """Process one 512-sample 16 kHz mono float32 frame on CPU."""
        self._ensure_loaded()
        assert self._iterator is not None
        import torch

        arr = np.asarray(frame_16k, dtype=np.float32).reshape(-1)
        self._samples_seen += int(arr.size)
        result = self._iterator(torch.from_numpy(arr), return_seconds=False)

        if self._fixed_silence_ms is not None:
            if not result:
                return None
            if "start" in result:
                return VADEvent(event="speech_start", sample_index=int(result["start"]))
            if "end" in result:
                return VADEvent(event="speech_end", sample_index=int(result["end"]))
            return None

        if result and "start" in result:
            self._silence_samples = 0
            if not self._in_speech:
                self._in_speech = True
                return VADEvent(event="speech_start", sample_index=int(result["start"]))
        if self._in_speech:
            self._spoken_samples += int(arr.size)
            energy = float(np.sqrt(np.mean(np.square(arr)))) if arr.size else 0.0
            if energy >= 0.015 or (result and "start" in result):
                self._silence_samples = 0
            else:
                self._silence_samples += int(arr.size)
            target_ms = compute_effective_silence_ms(self._patience, (self._spoken_samples / self.SAMPLE_RATE) * 1000.0)
            if (self._silence_samples / self.SAMPLE_RATE) * 1000.0 >= target_ms:
                self._in_speech = False
                self._spoken_samples = 0
                self._silence_samples = 0
                self._iterator.reset_states()
                return VADEvent(event="speech_end", sample_index=self._samples_seen)
        return None
