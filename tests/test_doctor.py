"""Unit tests for speakon doctor diagnostic helpers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from app.cli.doctor import CheckResult, run_checks
from app.core.config import Settings


def test_run_checks_reports_missing_ollama_tag(tmp_path: Path) -> None:
    settings = Settings(
        hf_home=tmp_path / "hf",
        llm_fast_model="qwen3.5-fast:9b",
        llm_deep_model="qwen3.5:9b",
        llm_alt_model="llama3.1:latest",
    )
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"models": [{"name": "qwen3.5-fast:9b"}]}
    mock_resp.raise_for_status.return_value = None

    with (
        patch("app.cli.doctor.shutil.which", return_value="/usr/bin/fake"),
        patch("app.cli.doctor._check_cuda_runtime", return_value=CheckResult("cuda", "ok", "mocked")),
        patch("app.cli.doctor.httpx.get", return_value=mock_resp),
    ):
        results = {item.name: item for item in run_checks(settings=settings, skip_docker_gpu=True)}

    assert results["ollama"].status == "ok"
    assert results["ollama:llm_fast_model"].status == "ok"
    assert results["ollama:llm_deep_model"].status == "fail"
    assert results["hf_home"].status == "ok"
