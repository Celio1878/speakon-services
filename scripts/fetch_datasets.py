"""Deterministic open-source Mandarin dataset downloader & SHA-256 lock verifier."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import httpx

DEFAULT_LOCK_PATH = Path(__file__).resolve().parent.parent / "datasets.lock.json"
DEFAULT_DATASETS_DIR = Path(__file__).resolve().parent.parent / "datasets"


def compute_sha256(path: Path) -> str:
    """Return lowercase hexadecimal SHA-256 digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_lock(lock_path: Path) -> dict[str, Any]:
    """Load dataset lockfile JSON."""
    payload: dict[str, Any] = json.loads(lock_path.read_text(encoding="utf-8"))
    return payload


def save_lock(lock_path: Path, lock_data: dict[str, Any]) -> None:
    """Persist formatted dataset lockfile JSON."""
    lock_path.write_text(json.dumps(lock_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def download_dataset(url: str, target: Path) -> str:
    """Download URL atomically into target and return computed SHA-256 hex."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".part")
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
            resp.raise_for_status()
            with tmp_path.open("wb") as handle:
                for chunk in resp.iter_bytes():
                    handle.write(chunk)
        tmp_path.replace(target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return compute_sha256(target)


def run_fetch(
    *,
    datasets_dir: Path,
    lock_path: Path,
    download: bool,
    verify: bool,
    update_lock: bool,
) -> int:
    """Execute download/verify/update-lock flow across all datasets."""
    lock_data = load_lock(lock_path)
    entries = lock_data.get("datasets", {})
    if not isinstance(entries, dict):
        raise ValueError("Invalid datasets.lock.json: 'datasets' must be an object")

    failed = False
    for key, entry in entries.items():
        filename = str(entry["filename"])
        url = str(entry["url"])
        expected_sha = str(entry.get("sha256", "")).strip().lower()
        target = datasets_dir / filename

        if download:
            need_dl = (
                update_lock or not target.exists() or (bool(expected_sha) and compute_sha256(target) != expected_sha)
            )
            if need_dl:
                print(f"[download] {key} -> {target.name}")
                actual_sha = download_dataset(url, target)
            else:
                actual_sha = compute_sha256(target)
                print(f"[cached] {key} ({target.name})")

            if update_lock:
                entry["sha256"] = actual_sha
                if "rolling_snapshot_date" in entry:
                    entry["rolling_snapshot_date"] = datetime.date.today().isoformat()
            elif expected_sha and actual_sha != expected_sha:
                print(f"[FAIL] SHA-256 mismatch for {key}: expected {expected_sha}, got {actual_sha}", file=sys.stderr)
                failed = True
                continue

        if verify:
            if not target.is_file():
                print(f"[FAIL] Missing dataset file for {key}: {target}", file=sys.stderr)
                failed = True
                continue
            actual_sha = compute_sha256(target)
            target_expected = str(entry.get("sha256", "")).strip().lower()
            if not target_expected or actual_sha != target_expected:
                print(
                    f"[FAIL] Verify failed for {key}: expected {target_expected!r}, got {actual_sha}",
                    file=sys.stderr,
                )
                failed = True
            else:
                size_mb = round(target.stat().st_size / (1024 * 1024), 2)
                print(f"[OK] {key}: {target.name} ({size_mb} MB) sha256={actual_sha[:16]}...")

    if update_lock:
        lock_data["updated_at"] = datetime.date.today().isoformat()
        save_lock(lock_path, lock_data)
        print(f"[updated] {lock_path}")

    return 1 if failed else 0


def main() -> int:
    """CLI entrypoint for dataset downloading and checksum verification."""
    parser = argparse.ArgumentParser(description="Fetch & verify open-source Mandarin datasets.")
    parser.add_argument("--download", action="store_true", help="Download missing/outdated datasets.")
    parser.add_argument("--verify", action="store_true", help="Verify local dataset files against datasets.lock.json.")
    parser.add_argument(
        "--update-lock",
        action="store_true",
        help="Recompute and record SHA-256 checksums (e.g., rolling CC-CEDICT snapshot) in datasets.lock.json.",
    )
    parser.add_argument("--dir", type=Path, default=DEFAULT_DATASETS_DIR, help="Target datasets directory.")
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK_PATH, help="Path to datasets.lock.json.")
    args = parser.parse_args()

    verify_flag = args.verify or (not args.download and not args.update_lock)
    return run_fetch(
        datasets_dir=args.dir,
        lock_path=args.lock,
        download=args.download,
        verify=verify_flag,
        update_lock=args.update_lock,
    )


if __name__ == "__main__":
    raise SystemExit(main())
