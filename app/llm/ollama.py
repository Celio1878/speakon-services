"""Ollama LLM adapter using host /api/tags and structured JSON /api/chat."""

from __future__ import annotations

import json
from typing import Any

import httpx

from app.core.config import Settings, get_settings
from app.core.resilience import CircuitBreaker, run_with_resilience
from app.llm.base import ChatMessage, ModelInfo, TModel, TutorReply
from app.llm.pinyin import enrich_mandarin_reply
from app.pipeline.speech_guards import (
    is_echoed_tutor_reply,
    is_repetitive_tutor_reply,
    pick_varied_safe_fallback,
    sanitize_assistant_text,
)


class OllamaLLMProvider:
    """Async Ollama adapter with trust_env=False, JSON schema enforcement, and repair fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.AsyncClient | None = None,
        timeout_sec: float | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._timeout_sec = timeout_sec if timeout_sec is not None else self._settings.llm_timeout_sec
        self._breaker = CircuitBreaker("llm:ollama")
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=self._settings.ollama_url.rstrip("/"),
            timeout=self._timeout_sec,
            trust_env=False,
        )

    async def aclose(self) -> None:
        """Close the underlying httpx client if owned by this instance."""
        if self._owns_client:
            await self._client.aclose()

    def _role_map(self) -> dict[str, str]:
        return {
            self._settings.llm_fast_model: "fast",
            self._settings.llm_deep_model: "deep",
            self._settings.llm_alt_model: "alt",
        }

    async def list_models(self) -> list[ModelInfo]:
        """Query host Ollama /api/tags (never pulls models)."""

        async def _fetch() -> dict[str, Any]:
            resp = await self._client.get("/api/tags")
            resp.raise_for_status()
            data: dict[str, Any] = resp.json()
            return data

        payload = await run_with_resilience(_fetch, breaker=self._breaker, timeout_sec=10.0, max_attempts=2)
        role_map = self._role_map()
        models: list[ModelInfo] = []
        seen: set[str] = set()
        for entry in payload.get("models", []):
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name", ""))
            if not name:
                continue
            seen.add(name)
            raw_size = entry.get("size")
            models.append(
                ModelInfo(
                    name=name,
                    role=role_map.get(name),
                    size_bytes=int(raw_size) if isinstance(raw_size, int) else None,
                    available=True,
                )
            )
        for configured_name, role in role_map.items():
            if configured_name not in seen:
                models.append(ModelInfo(name=configured_name, role=role, size_bytes=None, available=False))
        return models

    async def _raw_chat(
        self,
        messages: list[ChatMessage],
        *,
        model: str,
        think: bool,
        schema: dict[str, Any],
        num_predict: int = 800,
        num_ctx: int = 8192,
    ) -> str:
        body: dict[str, Any] = {
            "model": model,
            "messages": [m.model_dump() for m in messages],
            "stream": False,
            "format": schema,
            "options": {"num_ctx": num_ctx, "temperature": 0.65, "num_predict": num_predict},
        }
        if "qwen" in model.lower():
            body["think"] = think

        async def _call() -> str:
            resp = await self._client.post("/api/chat", json=body)
            resp.raise_for_status()
            payload = resp.json()
            message = payload.get("message", {})
            return str(message.get("content", "")).strip()

        return await run_with_resilience(_call, breaker=self._breaker, timeout_sec=self._timeout_sec, max_attempts=2)

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        model: str | None = None,
        target_language: str = "en",
        think: bool = False,
        num_predict: int = 800,
        num_ctx: int = 8192,
    ) -> TutorReply:
        """Send chat prompt to Ollama, parse TutorReply JSON (1 repair retry), and enrich Mandarin."""
        selected_model = model or self._settings.llm_fast_model
        schema = TutorReply.model_json_schema()

        raw = await self._raw_chat(
            messages,
            model=selected_model,
            think=think,
            schema=schema,
            num_predict=num_predict,
            num_ctx=num_ctx,
        )
        parsed = _parse_tutor_reply(raw)

        if parsed is None:
            repair_messages = [
                ChatMessage(
                    role="system",
                    content=(
                        "Convert the following text into valid JSON strictly matching this JSON Schema: "
                        f"{json.dumps(schema)}"
                    ),
                ),
                ChatMessage(role="user", content=raw[:6000]),
            ]
            repaired_raw = await self._raw_chat(
                repair_messages,
                model=selected_model,
                think=False,
                schema=schema,
                num_predict=num_predict,
                num_ctx=num_ctx,
            )
            parsed = _parse_tutor_reply(repaired_raw)
            if parsed is None:
                sanitized_fallback = sanitize_assistant_text(raw)
                fallback_text = sanitized_fallback or pick_varied_safe_fallback(target_language)
                parsed = TutorReply(reply=fallback_text, translation="", corrections=[])

        parsed.reply = sanitize_assistant_text(parsed.reply)
        recent_assistant = [m.content for m in messages if m.role == "assistant"]
        latest_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        if (
            not parsed.reply
            or is_echoed_tutor_reply(latest_user, parsed.reply)
            or is_repetitive_tutor_reply(parsed.reply, recent_assistant)
        ):
            retry_msgs = [
                *messages,
                ChatMessage(
                    role="system",
                    content=(
                        "Your last draft repeated earlier phrasing or echoed the learner. "
                        "Respond freshly with a different opening and follow-up question."
                    ),
                ),
            ]
            retried = _parse_tutor_reply(
                await self._raw_chat(
                    retry_msgs,
                    model=selected_model,
                    think=False,
                    schema=schema,
                    num_predict=num_predict,
                    num_ctx=num_ctx,
                )
            )
            if retried is not None:
                retried.reply = sanitize_assistant_text(retried.reply)
                if retried.reply and not is_repetitive_tutor_reply(retried.reply, recent_assistant):
                    parsed = retried
                else:
                    parsed.reply = pick_varied_safe_fallback(target_language, recent_assistant)
            else:
                parsed.reply = pick_varied_safe_fallback(target_language, recent_assistant)

        if target_language.lower() == "zh":
            parsed = enrich_mandarin_reply(parsed)
        return parsed

    async def chat_json(
        self,
        messages: list[ChatMessage],
        response_model: type[TModel],
        *,
        model: str | None = None,
        think: bool = False,
        num_predict: int = 700,
    ) -> TModel:
        """Send structured JSON prompt to Ollama with schema validation and 1 repair retry."""
        selected_model = model or self._settings.llm_deep_model
        schema = response_model.model_json_schema()
        raw = await self._raw_chat(
            messages,
            model=selected_model,
            think=think,
            schema=schema,
            num_predict=num_predict,
        )
        parsed = _parse_json_model(raw, response_model)
        if parsed is None:
            repair_messages = [
                ChatMessage(
                    role="system",
                    content=(
                        "Convert the following text into valid JSON strictly matching this JSON Schema: "
                        f"{json.dumps(schema)}"
                    ),
                ),
                ChatMessage(role="user", content=raw[:3000]),
            ]
            repaired_raw = await self._raw_chat(
                repair_messages,
                model=selected_model,
                think=False,
                schema=schema,
                num_predict=num_predict,
            )
            parsed = _parse_json_model(repaired_raw, response_model)
            if parsed is None:
                raise ValueError(f"Ollama returned invalid JSON for {response_model.__name__}")
        return parsed


def _parse_json_model(raw: str, model_cls: type[TModel]) -> TModel | None:
    """Parse JSON string into `model_cls`, stripping markdown fences if present."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(line for line in lines if not line.strip().startswith("```")).strip()
    try:
        return model_cls.model_validate_json(cleaned)
    except Exception:  # noqa: BLE001
        return None


def _parse_tutor_reply(raw: str) -> TutorReply | None:
    """Parse JSON string into TutorReply, stripping markdown fences if present."""
    return _parse_json_model(raw, TutorReply)
