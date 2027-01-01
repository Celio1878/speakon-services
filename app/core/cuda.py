"""CUDA shared-library discovery and Hugging Face cache setup for lazy AI imports."""

from __future__ import annotations

import ctypes
import importlib.util
import os
from pathlib import Path

from app.core.config import Settings, get_settings

_CONFIGURED = False


def _discover_nvidia_lib_dirs() -> list[Path]:
    """Return site-packages `nvidia/*/lib` directories installed alongside torch cu128."""
    dirs: list[Path] = []
    for pkg_name in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_runtime"):
        try:
            spec = importlib.util.find_spec(pkg_name)
        except ModuleNotFoundError:
            continue
        if spec is None or not spec.submodule_search_locations:
            continue
        for location in spec.submodule_search_locations:
            lib_dir = Path(location) / "lib"
            if lib_dir.is_dir():
                dirs.append(lib_dir)
    return dirs


def _preload_shared_libs(lib_dirs: list[Path]) -> None:
    """Preload cuBLAS 12 and cuDNN 9 shared objects with RTLD_GLOBAL for CTranslate2."""
    targets = ("libcublas.so.12", "libcublasLt.so.12", "libcudnn.so.9")
    for lib_dir in lib_dirs:
        for filename in targets:
            candidate = lib_dir / filename
            if candidate.is_file():
                try:
                    ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    continue


def configure_ai_runtime(settings: Settings | None = None) -> None:
    """Export HF_HOME and ensure CUDA/espeak shared libraries are discoverable before AI imports."""
    global _CONFIGURED
    cfg = settings or get_settings()

    os.environ.setdefault("HF_HOME", str(cfg.hf_home))

    if not os.environ.get("PHONEMIZER_ESPEAK_LIBRARY"):
        lib_espeak = Path("/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1")
        if lib_espeak.is_file():
            os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = str(lib_espeak)

    if _CONFIGURED:
        return

    lib_dirs = _discover_nvidia_lib_dirs()
    if lib_dirs:
        existing = os.environ.get("LD_LIBRARY_PATH", "")
        parts = [str(d) for d in lib_dirs if str(d) not in existing.split(":")]
        if parts:
            os.environ["LD_LIBRARY_PATH"] = ":".join(parts + ([existing] if existing else []))
        _preload_shared_libs(lib_dirs)

    _CONFIGURED = True
