"""Manifest and downloader for open-source speech models (zero GPL dependencies)."""

from __future__ import annotations

import argparse
import hashlib
import os
import tarfile
from dataclasses import dataclass
from pathlib import Path

import httpx

from app.core.config import get_settings


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Pinned open-source speech model reference."""

    key: str
    repo_id: str
    license_id: str
    purpose: str


HF_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec("stt-small", "Systran/faster-whisper-small", "MIT", "Primary low-VRAM STT"),
    ModelSpec("stt-medium", "Systran/faster-whisper-medium", "MIT", "High-accuracy STT option"),
    ModelSpec("tts-kokoro", "hexgrad/Kokoro-82M", "Apache-2.0", "GPU multilingual TTS (EN/ES/ZH/FR/IT/PT)"),
    ModelSpec("tts-piper-voices", "rhasspy/piper-voices", "MIT", "CPU ONNX voice packs (PT/EN/ES/ZH/DE/IT/FR)"),
)

# Archived MIT standalone Piper binary (NOT piper-tts>=1.3 which is GPL-3.0).
PIPER_BINARY_TAG = "2023.11.14-2"
PIPER_BINARY_URL = f"https://github.com/rhasspy/piper/releases/download/{PIPER_BINARY_TAG}/piper_linux_x86_64.tar.gz"
# Pinned SHA-256 of rhasspy/piper 2023.11.14-2 piper_linux_x86_64.tar.gz
PIPER_BINARY_SHA256 = "a50cb45f355b7af1f6d758c1b360717877ba0a398cc8cbe6d2a7a3a26e225992"

PIPER_VOICES: dict[str, str] = {
    "pt": "pt/pt_BR/edresson/low/pt_BR-edresson-low.onnx",
    "en": "en/en_US/lessac/medium/en_US-lessac-medium.onnx",
    "es": "es/es_MX/claude/high/es_MX-claude-high.onnx",
    "zh": "zh/zh_CN/huayan/medium/zh_CN-huayan-medium.onnx",
    "de": "de/de_DE/thorsten/high/de_DE-thorsten-high.onnx",
    "it": "it/it_IT/riccardo/x_low/it_IT-riccardo-x_low.onnx",
    "fr": "fr/fr_FR/tom/medium/fr_FR-tom-medium.onnx",
}


def verify_sha256(path: Path, expected_hex: str) -> bool:
    """Return True when file digest matches expected lowercase hex SHA-256."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected_hex.lower()


def _safe_extract_tar_gz(archive: Path, dest_dir: Path) -> None:
    """Extract tar.gz archive safely, blocking path traversal and unsafe links."""
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            target_path = (dest_resolved / member.name).resolve()
            if not (target_path == dest_resolved or str(target_path).startswith(f"{dest_resolved}{os.sep}")):
                raise RuntimeError(f"Unsafe tar entry outside target directory: {member.name}")
            if member.issym() or member.islnk():
                link_target = (target_path.parent / member.linkname).resolve()
                if not str(link_target).startswith(f"{dest_resolved}{os.sep}"):
                    raise RuntimeError(f"Unsafe tar symlink: {member.name} -> {member.linkname}")
        tar.extractall(dest_resolved, filter="data")


def download_piper_binary(target_dir: Path) -> Path:
    """Download, SHA-256 verify, and extract the MIT standalone Piper release binary."""
    target_dir.mkdir(parents=True, exist_ok=True)
    piper_bin = target_dir / "piper" / "piper"
    archive = target_dir / "piper_linux_x86_64.tar.gz"
    if not archive.exists() or not verify_sha256(archive, PIPER_BINARY_SHA256):
        with httpx.stream("GET", PIPER_BINARY_URL, follow_redirects=True, timeout=60.0) as resp:
            resp.raise_for_status()
            with archive.open("wb") as handle:
                for chunk in resp.iter_bytes():
                    handle.write(chunk)
        if not verify_sha256(archive, PIPER_BINARY_SHA256):
            archive.unlink(missing_ok=True)
            raise RuntimeError("SHA-256 verification failed for Piper standalone binary")
    if not piper_bin.is_file():
        _safe_extract_tar_gz(archive, target_dir)
    if not piper_bin.is_file():
        raise RuntimeError(f"Expected extracted Piper binary missing at {piper_bin}")
    return piper_bin


def main() -> int:
    """Inspect or download open-source speech model weights into SPEAKON_HF_HOME."""
    parser = argparse.ArgumentParser(description="Verify or cache SpeakOn speech models.")
    parser.add_argument("--download", action="store_true", help="Download HF models & Piper binary.")
    args = parser.parse_args()

    settings = get_settings()
    os.environ.setdefault("HF_HOME", str(settings.hf_home))

    print(f"HF_HOME={settings.hf_home}")
    for spec in HF_MODELS:
        print(f" - {spec.key}: {spec.repo_id} ({spec.license_id}) — {spec.purpose}")
    print(f" - piper-binary: {PIPER_BINARY_TAG} MIT ({PIPER_BINARY_URL})")
    print(f" - piper-voices: {', '.join(sorted(PIPER_VOICES))}")

    if not args.download:
        print("Dry manifest check complete. Re-run with --download in Phase 1 to fetch weights.")
        return 0

    from huggingface_hub import snapshot_download

    settings.hf_home.mkdir(parents=True, exist_ok=True)
    for spec in HF_MODELS:
        if spec.key == "tts-piper-voices":
            allow = [f"{v}*" for v in PIPER_VOICES.values()]
            snapshot_download(repo_id=spec.repo_id, allow_patterns=allow)
        else:
            snapshot_download(repo_id=spec.repo_id)
    download_piper_binary(settings.data_dir / "bin")
    print("All models cached and verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
