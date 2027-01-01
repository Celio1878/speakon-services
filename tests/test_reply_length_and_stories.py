"""Unit and API tests for reply_length budgets, story detection, and repetition guards."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.llm.prompts import build_tutor_messages
from app.llm.reply_length import detect_longform_intent, normalize_reply_length, resolve_turn_budget
from app.pipeline.speech_guards import is_repetitive_tutor_reply
from app.tts.chunker import split_sentences
from tests.conftest import build_test_app, login_via_otp


def test_longform_intent_detection_multilingual() -> None:
    assert detect_longform_intent("Tell me a story to practice listening.") == "story"
    assert detect_longform_intent("Me conta uma história para treinar escuta.") == "story"
    assert detect_longform_intent("Cuéntame un cuento breve por favor.") == "story"
    assert detect_longform_intent("请给我讲个故事。") == "story"
    assert detect_longform_intent("Explain this grammar in detail.") == "detailed"
    assert detect_longform_intent("How was your weekend?") is None


def test_resolve_turn_budget_and_prompt_scaling() -> None:
    assert normalize_reply_length("invalid") == "natural"
    short_b = resolve_turn_budget("short", "Hi there")
    nat_b = resolve_turn_budget("natural", "Hi there")
    det_b = resolve_turn_budget("detailed", "Hi there")
    story_b = resolve_turn_budget("short", "Tell me a story about Tokyo")
    assert short_b.num_predict == 450 and nat_b.num_predict == 800
    assert det_b.num_predict == 1150 and story_b.mode == "story" and story_b.num_predict == 1400

    msgs = build_tutor_messages("Tell me a story", target_language="en", reply_length="short")
    assert "150-260 words" in msgs[0].content
    assert "<= 35 words" not in msgs[0].content


def test_repetition_guard_allows_long_story_after_short_reply() -> None:
    short_prev = "I love coffee shops in the morning."
    long_story = (
        "Every morning in Lisbon I walked past tiny coffee shops where the smell of warm pastries drifted into "
        "the street. One rainy Tuesday I sat near the window and started talking with an older baker who had "
        "worked there for forty years. He taught me why patience matters in bread and in learning a new language. "
        "What kind of morning routine helps you feel calm before a busy day?"
    )
    assert is_repetitive_tutor_reply(long_story, [short_prev]) is False
    assert is_repetitive_tutor_reply(short_prev, [short_prev]) is True


def test_split_sentences_preserves_multi_paragraph_story_chunks() -> None:
    story = (
        "It was a foggy morning in Porto. Ana grabbed her umbrella and walked toward the river.\n\n"
        "Near the bridge, a street violinist played a melody she recognized from childhood. "
        "What do you think happened next?"
    )
    chunks = split_sentences(story)
    assert len(chunks) >= 3
    assert any("foggy morning" in c for c in chunks)
    assert any("happened next" in c for c in chunks)


def test_settings_and_turn_forward_reply_length_and_story_budget(tmp_path: Path) -> None:
    app, mailer = build_test_app(tmp_path)
    with TestClient(app) as client:
        auth = login_via_otp(client, mailer, email="story@example.invalid")
        headers = {"Authorization": f"Bearer {auth['access_token']}"}

        patch_res = client.patch("/api/me/settings", headers=headers, json={"reply_length": "detailed"})
        assert patch_res.status_code == 200
        assert patch_res.json()["reply_length"] == "detailed"

        sess_res = client.post("/api/sessions", headers=headers, json={"target_language": "en", "topic": "travel"})
        assert sess_res.status_code == 201
        session_id = sess_res.json()["id"]

        client.post(
            f"/api/sessions/{session_id}/turn",
            headers=headers,
            data={"text": "How do you pack?", "reply_length": "short"},
        )
        assert app.state.llm_provider.last_num_predict == 450

        client.post(
            f"/api/sessions/{session_id}/turn",
            headers=headers,
            data={"text": "Tell me a story about traveling by train."},
        )
        assert app.state.llm_provider.last_num_predict == 1400
        assert app.state.llm_provider.last_num_ctx == 8192
