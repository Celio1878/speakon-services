"""CPU unit & Hypothesis property tests for FSRS replay, offline pack integrity & sync idempotency."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from app.mandarin.fsrs_service import replay_fsrs_logs
from app.mandarin.models import FSRSReviewLog
from app.mandarin.offline_pack import build_mandarin_pack
from tests.conftest import build_test_app, login_via_otp


@given(
    deltas_hours=st.lists(st.integers(min_value=1, max_value=240), min_size=1, max_size=8),
    ratings=st.lists(st.integers(min_value=1, max_value=4), min_size=1, max_size=8),
)
@settings(max_examples=35, deadline=None)
def test_fsrs_replay_invariants_and_permutation_invariance(deltas_hours: list[int], ratings: list[int]) -> None:
    """Due date is never before reviewed_at and replay result is independent of list arrival order."""
    n = min(len(deltas_hours), len(ratings))
    base = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    logs: list[FSRSReviewLog] = []
    cursor = base
    for idx in range(n):
        cursor = cursor + timedelta(hours=deltas_hours[idx])
        logs.append(
            FSRSReviewLog(
                id=f"00000000-0000-0000-0000-{idx:012d}",
                user_id="u1",
                study_item_id="item1",
                rating=ratings[idx],
                review_duration_ms=1200,
                reviewed_at=cursor,
            )
        )

    card_fwd, reps_fwd, lapses_fwd, state_fwd = replay_fsrs_logs(logs, initial_due=base)
    card_rev, reps_rev, lapses_rev, state_rev = replay_fsrs_logs(list(reversed(logs)), initial_due=base)

    assert card_fwd.due is not None
    assert card_fwd.due >= cursor
    assert reps_fwd == n
    assert reps_rev == reps_fwd
    assert lapses_rev == lapses_fwd
    assert state_rev == state_fwd
    assert card_fwd.to_json() == card_rev.to_json()


def test_sync_idempotency_and_offline_pack_integrity(tmp_path: Path) -> None:
    """Sending identical delta sync batch twice inserts one set of rows; pack builds cleanly with ETag."""
    app, mailer = build_test_app(tmp_path)
    with TestClient(app) as client:
        tokens = login_via_otp(client, mailer, "sync-user@example.invalid")
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}

        review_id = str(uuid4())
        attempt_id = str(uuid4())
        batch = {
            "review_logs": [
                {
                    "id": review_id,
                    "item_type": "hanzi",
                    "target_key": "茶",
                    "rating": 3,
                    "review_duration_ms": 1400,
                    "reviewed_at": "2026-12-04T15:00:00Z",
                    "hsk_level": 1,
                }
            ],
            "writing_attempts": [
                {
                    "id": attempt_id,
                    "char": "茶",
                    "mode": "blind",
                    "accuracy_score": 94.5,
                    "mistakes_count": 0,
                    "strokes_completed": 9,
                    "duration_ms": 4200,
                }
            ],
            "queued_ai_requests": [
                {"client_id": "q1", "kind": "dissect", "text": "我在家喝热茶。", "native_lang": "pt-BR"}
            ],
        }

        r1 = client.post("/api/mandarin/sync", json=batch, headers=headers)
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["ingested"] == {"review_logs": 1, "writing_attempts": 1, "queued_ai_requests": 1}
        assert len(d1["study_items"]) == 1
        assert d1["study_items"][0]["reps"] == 1
        assert d1["queued_ai_results"][0]["result"]["cached"] is False

        # Replaying the exact same batch produces zero duplicate rows.
        r2 = client.post("/api/mandarin/sync", json=batch, headers=headers)
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["ingested"]["review_logs"] == 0
        assert d2["ingested"]["writing_attempts"] == 0
        assert len(d2["study_items"]) == 1
        assert d2["study_items"][0]["reps"] == 1
        assert d2["queued_ai_results"][0]["result"]["cached"] is True

        # Offline starter pack manifest + SQLite download + ETag 304 check.
        m_resp = client.get("/api/mandarin/offline-pack/manifest?tier=starter", headers=headers)
        assert m_resp.status_code == 200
        manifest = m_resp.json()
        assert manifest["integrity"] == "ok"
        assert manifest["size_bytes"] <= 5 * 1024 * 1024

        dl_resp = client.get("/api/mandarin/offline-pack?tier=starter", headers=headers)
        assert dl_resp.status_code == 200
        assert dl_resp.headers["etag"] == manifest["etag"]
        pack_file = tmp_path / "downloaded_starter.sqlite"
        pack_file.write_bytes(dl_resp.content)
        conn = sqlite3.connect(str(pack_file))
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        foundations_row = conn.execute("SELECT value FROM pack_metadata WHERE key = 'foundations_json'").fetchone()
        assert foundations_row is not None
        assert "tones" in json.loads(foundations_row[0])
        conn.close()

        not_mod = client.get(
            "/api/mandarin/offline-pack?tier=starter",
            headers={**headers, "If-None-Match": manifest["etag"]},
        )
        assert not_mod.status_code == 304

        # Standalone build_mandarin_pack helper writes checksum manifest cleanly.
        full_manifest = build_mandarin_pack(app.state.engine, tmp_path / "full.sqlite", tier="full")
        assert full_manifest["counts"]["grammar_rules"] >= 18
