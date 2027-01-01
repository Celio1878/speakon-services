"""Export FastAPI OpenAPI 3.1 schema and verify against committed openapi.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.main import create_app

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = ROOT / "openapi.json"


def render_schema() -> str:
    """Return deterministic formatted OpenAPI JSON."""
    schema = create_app(auto_init_db=False).openapi()
    return json.dumps(schema, indent=2, sort_keys=True) + "\n"


def main() -> int:
    """Write openapi.json or verify it matches the current FastAPI schema."""
    parser = argparse.ArgumentParser(description="Export or check SpeakOn OpenAPI schema.")
    parser.add_argument("--check", action="store_true", help="Fail if openapi.json is stale.")
    args = parser.parse_args()

    rendered = render_schema()
    if args.check:
        if not SCHEMA_PATH.exists():
            print(f"Missing {SCHEMA_PATH}")
            return 1
        current = SCHEMA_PATH.read_text(encoding="utf-8")
        if current != rendered:
            print("openapi.json is out of date. Run: uv run python scripts/export_openapi.py")
            return 1
        print("openapi.json matches FastAPI schema.")
        return 0

    SCHEMA_PATH.write_text(rendered, encoding="utf-8")
    print(f"Wrote {SCHEMA_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
