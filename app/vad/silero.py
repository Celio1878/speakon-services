"""Silero VAD CPU streaming detector (16 kHz, 600 ms silence end-of-turn)."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.vad.base import VADEvent


class SileroVADProvider:
    """Zero-VRAM CPU Silero VAD turn detector."""

    SAMPLE_RATE = 16000
    FRAME_SAMPLES = 512

    def __init__(self, *, threshold: float = 0.5, min_silence_duration_ms: int = 600) -> None:
        self._threshold = threshold
        self._min_silence_duration_ms = min_silence_duration_ms
        self._model: Any | None = None
        self._iterator: Any | None = None

    def _ensure_loaded(self) -> None:
        if self._iterator is not None:
            return
        import torch
        from silero_vad import VADIterator, load_silero_vad

        torch.set_num_threads(1)
        self._model = load_silero_vad(onnx=False)
        self._iterator = VADIterator(
            self._model,
            threshold=self._threshold,
            sampling_rate=self.SAMPLE_RATE,
            min_silence_duration_ms=self._min_silence_duration_ms,
        )

    def preload(self) -> None:
        """Warm up Silero VAD weights on CPU."""
        self._ensure_loaded()

    def reset(self) -> None:
        """Reset streaming state for a new audio turn."""
        if self._iterator is not None:
            self._iterator.reset_states()

    def process_frame(self, frame_16k: np.ndarray) -> VADEvent | None:
        """Process one 512-sample 16 kHz mono float32 frame on CPU."""
        self._ensure_loaded()
        assert self._iterator is not None
        import torch

        tensor = torch.from_numpy(np.asarray(frame_16k, dtype=np.float32).reshape(-1))
        result = self._iterator(tensor, return_seconds=False)
        if not result:
            return None
        if "start" in result:
            return VADEvent(event="speech_start", sample_index=int(result["start"]))
        if "end" in result:
            return VADEvent(event="speech_end", sample_index=int(result["end"]))
        return None
