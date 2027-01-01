"""On-demand coaching assists (hint & simplify) without polluting conversation history."""

from __future__ import annotations

from typing import Literal

from sqlmodel import Session, select

from app.db.models import ConversationSession, MessageTurn
from app.llm.base import ChatMessage, LLMProvider
from app.llm.prompts import LANGUAGE_LABELS, NATIVE_EXPLANATION_LABELS
from app.pipeline.assist_models import AssistHint, AssistRequest, AssistResponse, HintDraft, SimplifyDraft

__all__ = ["AssistHint", "AssistRequest", "AssistResponse", "generate_coaching_assist"]

_CEFR_STEP_DOWN = {"C2": "C1", "C1": "B2", "B2": "B1", "B1": "A2", "A2": "A1", "A1": "A1"}


def _to_pinyin(text: str) -> str | None:
    try:
        from pypinyin import Style, pinyin

        return " ".join(part[0] for part in pinyin(text, style=Style.TONE, heteronym=False) if part)
    except Exception:  # noqa: BLE001
        return None


async def generate_coaching_assist(
    db: Session,
    *,
    conv: ConversationSession,
    llm: LLMProvider,
    mode: Literal["hint", "simplify"],
    model_override: str | None = None,
) -> AssistResponse:
    """Generate contextual reply hints or simplify the latest tutor turn without persisting."""
    turns = db.exec(
        select(MessageTurn).where(MessageTurn.session_id == conv.id).order_by(MessageTurn.turn_index.asc())  # type: ignore[attr-defined]
    ).all()
    recent = turns[-4:]
    lang = conv.target_language.lower()
    lang_label = LANGUAGE_LABELS.get(lang, lang)
    native_label = NATIVE_EXPLANATION_LABELS.get(conv.native_language, "English")
    selected_model = model_override or conv.model_name
    pinyin_rule = " Fill 'pinyin' with tone-marked Pinyin." if lang == "zh" else " Keep 'pinyin' null."

    if mode == "simplify":
        last_reply = recent[-1].assistant_reply if recent else ""
        if not last_reply:
            return AssistResponse(mode="simplify", simplified_reply="", translation="")
        easier = _CEFR_STEP_DOWN.get(conv.cefr_level.upper(), "A1")
        msgs = [
            ChatMessage(
                role="system",
                content=(
                    f"Rewrite the tutor message in simpler {lang_label} at CEFR {easier}. "
                    f"Provide 'translation' in {native_label}.{pinyin_rule}"
                ),
            ),
            ChatMessage(role="user", content=last_reply),
        ]
        draft = await llm.chat_json(msgs, SimplifyDraft, model=selected_model, think=False, num_predict=260)
        py = draft.pinyin or (_to_pinyin(draft.simplified_reply) if lang == "zh" else None)
        return AssistResponse(
            mode="simplify",
            simplified_reply=draft.simplified_reply,
            translation=draft.translation,
            pinyin=py,
        )

    snippet = "\n".join(f"Learner: {t.user_text}\nTutor: {t.assistant_reply}" for t in recent) or f"Topic: {conv.topic}"
    msgs = [
        ChatMessage(
            role="system",
            content=(
                f"Generate exactly 3 short, natural learner reply options in {lang_label} at CEFR {conv.cefr_level}. "
                f"Write each 'translation' in {native_label}.{pinyin_rule}"
            ),
        ),
        ChatMessage(role="user", content=snippet),
    ]
    draft_hints = await llm.chat_json(msgs, HintDraft, model=selected_model, think=False, num_predict=320)
    hints = draft_hints.hints[:3]
    if lang == "zh":
        for h in hints:
            h.pinyin = h.pinyin or _to_pinyin(h.text)
    return AssistResponse(mode="hint", hints=hints)
