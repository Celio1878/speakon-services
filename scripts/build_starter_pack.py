"""Build the HSK 1-2 starter offline SQLite pack (<= 5 MB target) for mobile bundling."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sqlmodel import Session  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.core.db import create_db_engine, init_db  # noqa: E402
from app.mandarin.offline_pack import build_mandarin_pack  # noqa: E402
from app.mandarin.seeder import seed_mandarin_curriculum, seed_mandarin_datasets  # noqa: E402

MAX_STARTER_BYTES = 5 * 1024 * 1024


def main() -> int:
    """Export starter HSK 1-2 SQLite pack, verify integrity, and enforce 5 MB ceiling."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Build <= 5 MB HSK 1-2 Mandarin starter SQLite pack.")
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.data_dir / "mandarin_packs" / "starter_hsk12.sqlite",
        help="Destination SQLite file path.",
    )
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        default=None,
        help="Optional open-source datasets directory to seed into source DB before building pack.",
    )
    args = parser.parse_args()

    engine = create_db_engine(settings)
    init_db(engine)
    with Session(engine) as db:
        seed_mandarin_curriculum(db)
        if args.datasets_dir is not None:
            seed_mandarin_datasets(db, args.datasets_dir)

    manifest = build_mandarin_pack(engine, args.output, tier="starter", max_hsk_level=2)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    if int(manifest["size_bytes"]) > MAX_STARTER_BYTES:
        print(
            f"Starter pack exceeded 5 MB cap: {manifest['size_bytes']} > {MAX_STARTER_BYTES}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
