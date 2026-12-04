"""CPU unit tests for VAD event lifecycle using FakeVADProvider."""

from __future__ import annotations

import numpy as np

from tests.fakes import FakeVADProvider


def test_fake_vad_emits_start_and_end_after_600ms_silence() -> None:
    vad = FakeVADProvider(threshold=0.05)
    speech_frame = np.full(512, 0.2, dtype=np.float32)
    silence_frame = np.zeros(512, dtype=np.float32)

    ev1 = vad.process_frame(speech_frame)
    assert ev1 is not None and ev1.event == "speech_start"

    # 19 silence frames * 512 / 16000 = 608 ms >= 600 ms
    events = [vad.process_frame(silence_frame) for _ in range(20)]
    emitted = [e for e in events if e is not None]
    assert len(emitted) == 1
    assert emitted[0].event == "speech_end"

    vad.reset()
    ev2 = vad.process_frame(speech_frame)
    assert ev2 is not None and ev2.event == "speech_start"
