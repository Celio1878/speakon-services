"""Unit tests for OllamaLLMProvider using mocked HTTP transport."""

from __future__ import annotations

import json

import httpx

from app.core.config import Settings
from app.llm.base import ChatMessage
from app.llm.ollama import OllamaLLMProvider


async def test_ollama_list_models_maps_roles_and_availability() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(
            200,
            json={
                "models": [
                    {"name": "qwen3.5-fast:9b", "size": 6600000000},
                    {"name": "qwen3.5:9b", "size": 6600000000},
                ]
            },
        )

    client = httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(_handler))
    provider = OllamaLLMProvider(settings=Settings(), client=client)
    models = await provider.list_models()
    by_name = {m.name: m for m in models}
    assert by_name["qwen3.5-fast:9b"].role == "alt"
    assert by_name["qwen3.5-fast:9b"].available is True
    assert by_name["llama3.1:latest"].role == "fast"
    assert by_name["llama3.1:latest"].available is False


async def test_ollama_chat_repairs_invalid_json_and_enriches_mandarin() -> None:
    calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content)
        if "qwen" in body["model"]:
            assert body["think"] is False
        assert body["options"]["num_ctx"] == 4096
        if calls == 1:
            return httpx.Response(200, json={"message": {"content": "not valid json"}})
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "reply": "我想喝咖啡。",
                            "translation": "Eu quero beber café.",
                            "corrections": [],
                            "suggested_followups": ["请给我一杯热美式。"],
                        }
                    )
                }
            },
        )

    client = httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(_handler))
    provider = OllamaLLMProvider(settings=Settings(), client=client)
    reply = await provider.chat(
        [ChatMessage(role="user", content="coffee")],
        model="qwen3.5-fast:9b",
        target_language="zh",
    )
    assert calls == 2
    assert reply.hanzi == "我想喝咖啡。"
    assert reply.pinyin is not None and "kā fēi" in reply.pinyin.lower()
