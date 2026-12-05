"""Unit tests for timeouts, retries, and circuit breakers."""

from __future__ import annotations

import pytest

from app.core.resilience import CircuitBreaker, CircuitOpenError, ProviderError, run_with_resilience


async def test_circuit_breaker_opens_after_threshold() -> None:
    breaker = CircuitBreaker("test", failure_threshold=2, recovery_timeout_sec=30.0)

    async def _boom() -> None:
        raise TimeoutError("timed out")

    with pytest.raises(ProviderError):
        await run_with_resilience(_boom, breaker=breaker, timeout_sec=1.0, max_attempts=1)
    assert not breaker.is_open

    with pytest.raises(ProviderError):
        await run_with_resilience(_boom, breaker=breaker, timeout_sec=1.0, max_attempts=1)
    assert breaker.is_open

    with pytest.raises(CircuitOpenError):
        await run_with_resilience(_boom, breaker=breaker, timeout_sec=1.0, max_attempts=1)


async def test_retries_transient_error_then_succeeds() -> None:
    breaker = CircuitBreaker("retry-test", failure_threshold=3)
    attempts = 0

    async def _flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise TimeoutError("first attempt failed")
        return "ok"

    result = await run_with_resilience(_flaky, breaker=breaker, timeout_sec=1.0, max_attempts=2)
    assert result == "ok"
    assert attempts == 2
    assert not breaker.is_open


def test_faster_whisper_cuda_oom_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import numpy as np

    from app.stt.faster_whisper import FasterWhisperSTTProvider

    calls: list[bool] = []

    class _CudaOOMModel:
        def transcribe(self, *_args: object, **_kwargs: object) -> tuple[list[object], object]:
            raise RuntimeError("CUDA failed with error out of memory")

    class _CpuFallbackModel:
        def transcribe(self, *_args: object, **_kwargs: object) -> tuple[list[object], object]:
            seg = SimpleNamespace(
                text="hello", words=[SimpleNamespace(word="hello", start=0.0, end=0.3, probability=0.98)]
            )
            info = SimpleNamespace(language="en", language_probability=0.99, duration=0.3)
            return [seg], info

    monkeypatch.setattr(
        "app.stt.faster_whisper.decode_audio_to_16k_mono",
        lambda _raw: np.zeros(1600, dtype=np.float32),
    )
    provider = FasterWhisperSTTProvider()
    provider._models[("small", "cuda", "int8_float16")] = _CudaOOMModel()

    def _stub_get_model(model_size: object, *, force_cpu: bool = False) -> object:
        calls.append(force_cpu)
        return _CpuFallbackModel() if force_cpu else _CudaOOMModel()

    provider._get_model = _stub_get_model  # type: ignore[method-assign]
    transcript = provider._transcribe_sync(b"RIFF-fake-wav", "en", "small")
    assert calls == [False, True]
    assert transcript.text == "hello"
    assert ("small", "cuda", "int8_float16") not in provider._models
