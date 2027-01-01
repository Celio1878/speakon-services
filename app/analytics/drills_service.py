"""Interactive Mistake & Trouble-Word Drill Bank backed by SQLite drill_items."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Literal

from pydantic import BaseModel
from sqlmodel import Session, select

from app.db.models import ConversationSession, DrillItem, GrammarCorrection, MessageTurn, PronunciationScore, utc_now

DrillStatus = Literal["focus", "practicing", "mastered"]


class DrillItemResponse(BaseModel):
    kind: Literal["grammar", "pronunciation"]
    language: str
    item_key: str
    label: str
    occurrences: int
    avg_confidence: float | None = None
    example_original: str | None = None
    example_corrected: str | None = None
    status: DrillStatus = "focus"
    practice_count: int = 0


class DrillStatusUpdateRequest(BaseModel):
    kind: Literal["grammar", "pronunciation"]
    language: str
    item_key: str
    label: str
    status: DrillStatus
    example_original: str | None = None
    example_corrected: str | None = None


def list_drill_items(
    db: Session, *, user_id: str, language: str | None = None, status_filter: str | None = None
) -> list[DrillItemResponse]:
    """Merge auto-detected grammar/pronunciation weaknesses with saved DrillItem states."""
    saved_rows = db.exec(select(DrillItem).where(DrillItem.user_id == user_id)).all()
    saved_map = {(r.kind, r.language, r.item_key): r for r in saved_rows}
    sessions = {
        s.id: s for s in db.exec(select(ConversationSession).where(ConversationSession.user_id == user_id)).all()
    }
    turns = {t.id: t for t in db.exec(select(MessageTurn).where(MessageTurn.user_id == user_id)).all()}

    items: list[DrillItemResponse] = []
    gram_counts: Counter[tuple[str, str]] = Counter()
    gram_examples: dict[tuple[str, str], GrammarCorrection] = {}
    for c in db.exec(select(GrammarCorrection)).all():
        turn = turns.get(c.turn_id)
        if not turn or turn.session_id not in sessions:
            continue
        lg = sessions[turn.session_id].target_language
        if language and lg != language.lower():
            continue
        gram_counts[(lg, c.category.lower())] += 1
        gram_examples[(lg, c.category.lower())] = c

    for (lg, cat), cnt in gram_counts.most_common(10):
        saved = saved_map.get(("grammar", lg, cat))
        ex = gram_examples[(lg, cat)]
        st: DrillStatus = saved.status if saved and saved.status in ("focus", "practicing", "mastered") else "focus"  # type: ignore[assignment]
        items.append(
            DrillItemResponse(
                kind="grammar",
                language=lg,
                item_key=cat,
                label=cat,
                occurrences=cnt,
                example_original=ex.original,
                example_corrected=ex.corrected,
                status=st,
                practice_count=saved.practice_count if saved else 0,
            )
        )

    word_scores: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in db.exec(select(PronunciationScore).where(PronunciationScore.user_id == user_id)).all():
        if language and row.language != language.lower():
            continue
        for w in json.loads(row.words_json or "[]"):
            if isinstance(w, dict) and w.get("flagged") and str(w.get("text", "")).strip():
                word_scores[(row.language, str(w["text"]).strip().lower())].append(
                    float(w.get("probability", 0.5)) * 100.0
                )

    for (lg, word), vals in sorted(word_scores.items(), key=lambda x: (-len(x[1]), x[0][1]))[:12]:
        saved = saved_map.get(("pronunciation", lg, word))
        st = saved.status if saved and saved.status in ("focus", "practicing", "mastered") else "focus"  # type: ignore[assignment]
        items.append(
            DrillItemResponse(
                kind="pronunciation",
                language=lg,
                item_key=word,
                label=word,
                occurrences=len(vals),
                avg_confidence=round(sum(vals) / len(vals), 1),
                status=st,
                practice_count=saved.practice_count if saved else 0,
            )
        )

    return [i for i in items if (not status_filter or i.status == status_filter)]


def upsert_drill_status(db: Session, *, user_id: str, payload: DrillStatusUpdateRequest) -> DrillItemResponse:
    """Create or update mastery status for a drill item and bump practice count."""
    lg, key = payload.language.lower(), payload.item_key.lower()
    row = db.exec(
        select(DrillItem).where(
            DrillItem.user_id == user_id,
            DrillItem.kind == payload.kind,
            DrillItem.language == lg,
            DrillItem.item_key == key,
        )
    ).first()
    if row is None:
        row = DrillItem(
            user_id=user_id,
            kind=payload.kind,
            language=lg,
            item_key=key,
            label=payload.label,
            example_original=payload.example_original,
            example_corrected=payload.example_corrected,
            status=payload.status,
            practice_count=1 if payload.status != "focus" else 0,
        )
    else:
        row.status = payload.status
        row.label = payload.label
        row.practice_count += 1
        row.updated_at = utc_now()
    db.add(row)
    db.commit()
    db.refresh(row)
    st: DrillStatus = row.status if row.status in ("focus", "practicing", "mastered") else "focus"  # type: ignore[assignment]
    return DrillItemResponse(
        kind=payload.kind,
        language=lg,
        item_key=key,
        label=row.label,
        occurrences=max(1, row.practice_count),
        example_original=row.example_original,
        example_corrected=row.example_corrected,
        status=st,
        practice_count=row.practice_count,
    )
