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
