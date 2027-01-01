"""Tests for 5-axis skill rubric, 12-week heatmap, drill bank mastery, and post-session debrief."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from sqlmodel import Session, select

from app.db.models import GrammarCorrection, MessageTurn
from tests.conftest import build_test_app, login_via_otp


def test_rubric_heatmap_drills_and_session_debrief(tmp_path: Path) -> None:
    app, mailer = build_test_app(tmp_path)
    with TestClient(app) as client:
        auth = login_via_otp(client, mailer, email="rubric@example.invalid")
        headers = {"Authorization": f"Bearer {auth['access_token']}"}

        s1 = client.post("/api/sessions", headers=headers, json={"target_language": "en", "topic": "coffee"}).json()
        sid1 = s1["id"]
        t1 = client.post(
            f"/api/sessions/{sid1}/turn", headers=headers, data={"text": "Yesterday I go to buy hot coffee and bread"}
        ).json()
        client.post(
            f"/api/sessions/{sid1}/turn",
            headers=headers,
            data={"text": "Usually I prefer espresso in the morning before work"},
        )

        # Seed a grammar correction on t1 so drill bank + debrief reflect recurring mistakes
        with Session(app.state.engine) as db:
            db.add(
                GrammarCorrection(
                    turn_id=t1["id"],
                    original="I go",
                    corrected="I went",
                    explanation="Use past simple for yesterday.",
                    category="verb-tense",
                )
            )
            turn_row = db.exec(select(MessageTurn).where(MessageTurn.id == t1["id"])).first()
            assert turn_row is not None
            db.commit()

        insights = client.get("/api/analytics/insights", headers=headers, params={"days": 30})
        assert insights.status_code == 200
        body = insights.json()
        assert body["skills"]["vocabulary"] > 0
        assert len(body["heatmap"]) == 84
        assert len(body["session_scores"]) == 1

        drills = client.get("/api/analytics/drills", headers=headers)
        assert drills.status_code == 200
        assert any(d["item_key"] == "verb-tense" for d in drills.json())

        upd = client.put(
            "/api/analytics/drills/status",
            headers=headers,
            json={
                "kind": "grammar",
                "language": "en",
                "item_key": "verb-tense",
                "label": "verb-tense",
                "status": "mastered",
            },
        )
        assert upd.status_code == 200
        assert upd.json()["status"] == "mastered"

        # Mastered grammar rule should no longer appear as top recommendation
        insights2 = client.get("/api/analytics/insights", headers=headers, params={"days": 30}).json()
        assert not any(r["focus_value"] == "verb-tense" for r in insights2["recommendations"])

        debrief = client.get(f"/api/sessions/{sid1}/debrief", headers=headers)
        assert debrief.status_code == 200
        db_body = debrief.json()
        assert db_body["user_turns"] == 2
        assert db_body["unique_word_count"] > 5
        assert len(db_body["corrections"]) == 1

        coach = client.post(f"/api/sessions/{sid1}/debrief/coach", headers=headers, json={})
        assert coach.status_code == 200
        assert len(coach.json()["strengths"]) >= 1
        assert coach.json()["next_challenge"]
