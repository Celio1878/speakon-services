"""CPU API integration tests for Mandarin curriculum, AI engines, HSK story constraint, audio & isolation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.llm.base import ChatMessage, TModel
from app.mandarin.models import DictionaryEntry
from app.mandarin.seeder import seed_mandarin_datasets
from tests.conftest import build_test_app, login_via_otp
from tests.fakes import FakeLLMProvider


class StoryRetryFakeLLM(FakeLLMProvider):
    """Emits an out-of-HSK-1 story first, then an in-level story on retry to test constraint guard."""

    def __init__(self) -> None:
        super().__init__()
        self.story_calls = 0

    async def chat_json(
        self,
        messages: list[ChatMessage],
        response_model: type[TModel],
        *,
        model: str | None = None,
        think: bool = False,
        num_predict: int = 700,
    ) -> TModel:
        if response_model.__name__ == "GradedStoryDraft":
            self.story_calls += 1
            if self.story_calls == 1:
                # Contains characters deliberately missing from HSK-1 table.
                return response_model.model_validate(
                    {
                        "title_zh": "超纲测试",
                        "title_translation": "Out of Level Test",
                        "sentences": [
                            {"simplified": "宇宙飞船穿过璀璨星云探索深邃银河。", "translation": "Spaceship flies."},
                        ],
                    }
                )
            return response_model.model_validate(
                {
                    "title_zh": "在家喝茶",
                    "title_translation": "Tea at Home",
                    "sentences": [
                        {"simplified": "今天我在家喝热茶。", "translation": "I drink hot tea at home today."},
                        {"simplified": "我的朋友来看书。", "translation": "My friend comes to read."},
                    ],
                }
            )
        return await super().chat_json(messages, response_model, model=model, think=think, num_predict=num_predict)


def test_curriculum_endpoints_dataset_seeder_and_ai_engines(tmp_path: Path) -> None:
    """Verify Foundations, grammar, nuances, passages, mini dataset seeder, AI caching & audio."""
    fake_llm = StoryRetryFakeLLM()
    app, mailer = build_test_app(tmp_path, llm=fake_llm)
    with TestClient(app) as client:
        tokens = login_via_otp(client, mailer, "mandarin-user@example.invalid")
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}

        f_resp = client.get("/api/mandarin/foundations", headers=headers)
        assert f_resp.status_code == 200
        assert len(f_resp.json()["tones"]) == 5
        assert len(f_resp.json()["writing_system"]["stroke_order_rules"]) == 7

        g_resp = client.get("/api/mandarin/grammar?hsk_level=3", headers=headers)
        assert g_resp.status_code == 200
        assert any(r["id"] == "hsk3-ba-disposal" for r in g_resp.json())

        n_curated = client.post("/api/mandarin/nuance", json={"words": ["认识", "知道", "了解"]}, headers=headers)
        assert n_curated.status_code == 200
        assert n_curated.json()["source"] == "curated"

        # Dynamic AI nuance + SQLite cache check.
        n_ai_1 = client.post("/api/mandarin/nuance", json={"words": ["帮助", "协助"]}, headers=headers)
        n_ai_2 = client.post("/api/mandarin/nuance", json={"words": ["帮助", "协助"]}, headers=headers)
        assert n_ai_1.status_code == 200 and n_ai_1.json()["cached"] is False
        assert n_ai_2.status_code == 200 and n_ai_2.json()["cached"] is True

        # Sentence Dissector & Composition Coach caching.
        d1 = client.post("/api/mandarin/dissect", json={"text": "我在家喝热茶。"}, headers=headers)
        d2 = client.post("/api/mandarin/dissect", json={"text": "我在家喝热茶。"}, headers=headers)
        assert d1.status_code == 200 and d1.json()["traditional"] == "我在家喝熱茶。"
        assert d1.json()["cached"] is False and d2.json()["cached"] is True

        c1 = client.post("/api/mandarin/compose", json={"text": "我喝茶昨天在家。"}, headers=headers)
        assert c1.status_code == 200 and c1.json()["score"] == 88

        # Story generator triggers retry when out_of_level_ratio > 0.05.
        s_resp = client.post(
            "/api/mandarin/stories/generate",
            json={"hsk_level": 1, "topic": "tea"},
            headers=headers,
        )
        assert s_resp.status_code == 200
        assert fake_llm.story_calls == 2
        assert s_resp.json()["out_of_level_ratio"] <= 0.05

        # Mandarin TTS audio synthesis reuses app/audio/{id} with caching.
        a1 = client.post("/api/mandarin/audio", json={"text": "你好吗"}, headers=headers)
        a2 = client.post("/api/mandarin/audio", json={"text": "你好吗"}, headers=headers)
        assert a1.status_code == 200 and a1.json()["cached"] is False
        assert a2.status_code == 200 and a2.json()["cached"] is True
        wav_resp = client.get(a1.json()["audio_url"], headers=headers)
        assert wav_resp.status_code == 200
        assert wav_resp.content.startswith(b"RIFF")


def test_dataset_seeder_mini_fixtures_and_user_isolation(tmp_path: Path) -> None:
    """Verify miniature dataset fixtures parse cleanly and sync IDs stay strictly user-isolated."""
    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    (ds_dir / "makemeahanzi_dictionary.txt").write_text(
        json.dumps(
            {
                "character": "茶",
                "definition": "tea",
                "pinyin": ["chá"],
                "decomposition": "⿱艹木",
                "etymology": {"type": "pictophonetic", "semantic": "艹", "phonetic": "余"},
                "radical": "艹",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (ds_dir / "makemeahanzi_graphics.txt").write_text(
        json.dumps(
            {
                "character": "茶",
                "strokes": ["M 100 700 L 900 700 Z"],
                "medians": [[[100, 700], [900, 700]]],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (ds_dir / "complete_hsk.json").write_text(
        json.dumps(
            [
                {
                    "simplified": "茶",
                    "radical": "艹",
                    "level": ["old-1"],
                    "frequency": 300,
                    "pos": ["n"],
                    "forms": [
                        {
                            "traditional": "茶",
                            "transcriptions": {"pinyin": "chá", "numeric": "cha2"},
                            "meanings": ["tea"],
                            "classifiers": ["杯"],
                        }
                    ],
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    app, mailer = build_test_app(tmp_path)
    from sqlmodel import Session, select

    with Session(app.state.engine) as db:
        stats = seed_mandarin_datasets(db, ds_dir)
        assert stats["hanzi_characters"] == 1
        assert db.exec(select(DictionaryEntry).where(DictionaryEntry.simplified == "茶")).first() is not None

    with TestClient(app) as client:
        u1 = login_via_otp(client, mailer, "alice@example.invalid")
        u2 = login_via_otp(client, mailer, "bob@example.invalid")
        h1 = {"Authorization": f"Bearer {u1['access_token']}"}
        h2 = {"Authorization": f"Bearer {u2['access_token']}"}

        char_res = client.get("/api/mandarin/chars/茶", headers=h1)
        assert char_res.status_code == 200
        assert char_res.json()["hsk_level"] == 1
        assert char_res.json()["radical"] == "艹"

        search_res = client.get("/api/mandarin/dictionary/search?q=tea", headers=h1)
        assert search_res.status_code == 200
        assert search_res.json()[0]["simplified"] == "茶"

        # User 2 cannot overwrite or steal User 1's FSRS log ID.
        rev: dict[str, Any] = client.post(
            "/api/mandarin/review/log",
            json={"id": "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee", "item_type": "hanzi", "target_key": "茶", "rating": 3},
            headers=h1,
        ).json()
        assert rev["inserted"] is True
        hijack = client.post(
            "/api/mandarin/review/log",
            json={"id": "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee", "item_type": "hanzi", "target_key": "茶", "rating": 1},
            headers=h2,
        )
        assert hijack.status_code == 403
