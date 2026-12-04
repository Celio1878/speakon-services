"""Toolchain, GPU, Hugging Face cache, and Ollama readiness checks."""

from __future__ import annotations

import ctypes.util
import importlib
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx

from app.core.config import Settings, get_settings

Status = Literal["ok", "warn", "fail"]


@dataclass(slots=True)
class CheckResult:
    """Outcome of a single diagnostic check."""

    name: str
    status: Status
    detail: str


def _check_binary(name: str, optional: bool = False) -> CheckResult:
    """Verify whether a CLI binary exists on PATH."""
    path = shutil.which(name)
    if path:
        return CheckResult(name=name, status="ok", detail=path)
    return CheckResult(
        name=name,
        status="warn" if optional else "fail",
        detail="not found on PATH" + (" (optional)" if optional else ""),
    )


def _check_nvidia_toolkit() -> CheckResult:
    """Verify Docker GPU passthrough using the CUDA base image."""
    if not shutil.which("docker"):
        return CheckResult(name="nvidia-container-toolkit", status="fail", detail="docker not installed")
    try:
        proc = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--gpus",
                "all",
                "nvidia/cuda:12.8.0-base-ubuntu24.04",
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return CheckResult(name="nvidia-container-toolkit", status="fail", detail=str(exc))

    if proc.returncode == 0:
        return CheckResult(name="nvidia-container-toolkit", status="ok", detail=proc.stdout.strip() or "GPU ready")
    lines = [line.strip() for line in (proc.stderr or proc.stdout).splitlines() if line.strip()]
    err_line = next((line for line in lines if "error" in line.lower()), lines[0] if lines else "unknown error")
    return CheckResult(name="nvidia-container-toolkit", status="fail", detail=err_line)


def _check_cuda_runtime() -> CheckResult:
    """Check CUDA availability via ctranslate2 (if installed) or nvidia-smi."""
    try:
        ct2 = importlib.import_module("ctranslate2")
        count = int(ct2.get_cuda_device_count())
        if count > 0:
            return CheckResult(name="cuda", status="ok", detail=f"ctranslate2 CUDA devices: {count}")
        return CheckResult(name="cuda", status="fail", detail="ctranslate2 reports 0 CUDA devices")
    except ImportError:
        pass

    if not shutil.which("nvidia-smi"):
        return CheckResult(name="cuda", status="fail", detail="neither ctranslate2 nor nvidia-smi available")
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return CheckResult(name="cuda", status="fail", detail=str(exc))
    if proc.returncode == 0:
        return CheckResult(name="cuda", status="ok", detail=f"nvidia-smi: {proc.stdout.strip()}")
    return CheckResult(name="cuda", status="fail", detail=(proc.stderr or proc.stdout).strip())


def _check_ollama(settings: Settings) -> list[CheckResult]:
    """Verify host Ollama reachability and configured model tags (no pulls)."""
    results: list[CheckResult] = []
    try:
        resp = httpx.get(f"{settings.ollama_url.rstrip('/')}/api/tags", timeout=5.0, trust_env=False)
        resp.raise_for_status()
        payload = resp.json()
        available = {str(m.get("name", "")) for m in payload.get("models", []) if isinstance(m, dict)}
        results.append(CheckResult(name="ollama", status="ok", detail=f"{len(available)} models via /api/tags"))
    except Exception as exc:  # noqa: BLE001
        results.append(CheckResult(name="ollama", status="fail", detail=f"unreachable at {settings.ollama_url}: {exc}"))
        return results

    configured = {
        "llm_fast_model": settings.llm_fast_model,
        "llm_deep_model": settings.llm_deep_model,
        "llm_alt_model": settings.llm_alt_model,
    }
    for label, tag in configured.items():
        if tag in available:
            results.append(CheckResult(name=f"ollama:{label}", status="ok", detail=tag))
        else:
            results.append(
                CheckResult(
                    name=f"ollama:{label}",
                    status="fail",
                    detail=f"{tag} missing from ollama list (zero-pull policy)",
                )
            )
    return results


def _check_espeak() -> CheckResult:
    """Verify espeak-ng CLI or shared library (required for Kokoro phonemization)."""
    cli_path = shutil.which("espeak-ng")
    if cli_path:
        return CheckResult(name="espeak-ng", status="ok", detail=cli_path)
    lib_path = ctypes.util.find_library("espeak-ng") or (
        "/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1"
        if Path("/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1").is_file()
        else None
    )
    if lib_path:
        return CheckResult(name="espeak-ng", status="ok", detail=f"shared library ({lib_path})")
    return CheckResult(name="espeak-ng", status="fail", detail="espeak-ng CLI and libespeak-ng.so.1 not found")


def _check_hf_home(settings: Settings) -> CheckResult:
    """Verify SPEAKON_HF_HOME path exists or is creatable/writable."""
    target = settings.hf_home
    if target.exists():
        writable = os.access(target, os.W_OK)
        return CheckResult(
            name="hf_home",
            status="ok" if writable else "fail",
            detail=f"{target} ({'writable' if writable else 'not writable'})",
        )
    parent = target.parent
    if parent.exists() and os.access(parent, os.W_OK):
        return CheckResult(name="hf_home", status="ok", detail=f"{target} (creatable)")
    return CheckResult(name="hf_home", status="warn", detail=f"{target} missing and parent not writable")


def run_checks(settings: Settings | None = None, skip_docker_gpu: bool = False) -> list[CheckResult]:
    """Execute all environment readiness checks and return structured results."""
    cfg = settings or get_settings()
    required_bins = ["uv", "bun", "docker", "terraform", "gh", "eas", "gddy", "gitleaks"]
    results = [_check_binary(b, optional=False) for b in required_bins]
    results.append(_check_espeak())
    results.append(_check_binary("resend", optional=True))
    results.append(_check_cuda_runtime())
    if not skip_docker_gpu:
        results.append(_check_nvidia_toolkit())
    results.extend(_check_ollama(cfg))
    results.append(_check_hf_home(cfg))
    return results


def main(skip_docker_gpu: bool = False) -> int:
    """Print human-readable diagnostic table and return exit code (0 if no failures)."""
    results = run_checks(skip_docker_gpu=skip_docker_gpu)
    has_failure = False
    for item in results:
        tag = item.status.upper().ljust(4)
        print(f"[{tag}] {item.name:<26} {item.detail}")
        if item.status == "fail":
            has_failure = True
    return 1 if has_failure else 0
