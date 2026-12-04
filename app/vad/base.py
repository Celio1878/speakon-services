"""VAD provider protocol and typed turn-detection events."""

from __future__ import annotations

from typing import Literal, Protocol

import numpy as np
from pydantic import BaseModel


class VADEvent(BaseModel):
    """Speech boundary event emitted by a streaming VAD detector."""

    event: Literal["speech_start", "speech_end"]
    sample_index: int


class VADProvider(Protocol):
    """Interface for streaming voice activity detection."""

    def reset(self) -> None:
        """Reset internal streaming state between utterances."""
        ...

    def process_frame(self, frame_16k: np.ndarray) -> VADEvent | None:
        """Inspect a 512-sample 16 kHz mono float32 frame and emit any boundary event."""
        ...
