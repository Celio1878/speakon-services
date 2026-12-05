"""FastAPI router for Mandarin Studio curriculum, lookup, AI engines, FSRS & offline sync."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import NAMESPACE_URL, uuid5

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import or_
from sqlmodel import Session, col, select

from app.auth.deps import get_current_user, get_db
from app.core.config import Settings, get_settings
from app.db.models import User, utc_now
from app.llm.base import LLMProvider
from app.mandarin.ai_engines import coach_composition, compare_nuance, dissect_sentence, generate_graded_story
from app.mandarin.fsrs_service import get_review_queue, record_review_log
from app.mandarin.linguistics import analyze_text_linguistics, build_radical_tree
from app.mandarin.models import (
    DictionaryEntry,
    GradedPassage,
    GrammarRule,
    HanziCharacter,
    NuancePair,
    RadicalComponent,
    WritingAttempt,
)
from app.mandarin.offline_pack import build_mandarin_pack, sync_mandarin_delta
from app.mandarin.seeder import get_foundations_content
from app.mandarin.strokes import build_stroke_matcher_index, match_freehand_strokes, validate_stroke_order
from app.pipeline.audio_store import LocalAudioStore
from app.tts.base import TTSProvider

router = APIRouter(prefix="/api/mandarin", tags=["mandarin"])


def _get_llm(request: Request) -> LLMProvider:
    llm: LLMProvider = request.app.state.llm_provider
    return llm


def _get_tts(request: Request) -> TTSProvider:
    tts: TTSProvider = request.app.state.tts_provider
    return tts


class LinguisticsAnalyzeRequest(BaseModel):
    """Input for deterministic Mandarin segmentation, OpenCC, Pinyin & sandhi analysis."""

    text: str = Field(min_length=1, max_length=5000)


class StrokeMatchRequest(BaseModel):
    """Freehand polyline candidate matcher input."""

    strokes: list[list[list[float]]] = Field(min_length=1, max_length=40)
    top_k: int = Field(default=10, ge=1, le=25)
    max_hsk_level: int | None = Field(default=None, ge=1, le=6)


class StrokeValidateRequest(BaseModel):
    """Validate single stroke against character median order."""

    char: str = Field(min_length=1, max_length=4)
    stroke_index: int = Field(ge=0, le=50)
    points: list[list[float]] = Field(min_length=2, max_length=500)


class DissectRequest(BaseModel):
    """Sentence Dissector payload."""

    text: str = Field(min_length=1, max_length=600)
    native_lang: str = Field(default="pt-BR", max_length=16)
    hsk_level: int = Field(default=2, ge=1, le=6)
    fast: bool = False


class NuanceRequest(BaseModel):
    """Nuance & Usage Comparator payload."""

    words: list[str] = Field(min_length=2, max_length=5)
    native_lang: str = Field(default="pt-BR", max_length=16)
    fast: bool = False

    @field_validator("words")
    @classmethod
    def _validate_words(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for word in values:
            item = word.strip()
            if not item or len(item) > 40:
                raise ValueError("Each nuance word must be 1..40 non-empty characters")
            cleaned.append(item)
        return cleaned


class ComposeRequest(BaseModel):
    """Composition Coach payload."""

    text: str = Field(min_length=1, max_length=1500)
    native_lang: str = Field(default="pt-BR", max_length=16)
    hsk_level: int = Field(default=2, ge=1, le=6)
    fast: bool = False


class StoryGenerateRequest(BaseModel):
    """HSK-constrained graded story generation request."""

    hsk_level: int = Field(default=2, ge=1, le=6)
    topic: str = Field(default="daily life", min_length=1, max_length=120)
    native_lang: str = Field(default="pt-BR", max_length=16)
    length_sentences: int = Field(default=5, ge=2, le=12)


class FSRSReviewLogRequest(BaseModel):
    """Idempotent review log submission."""

    id: str | None = Field(default=None, max_length=64)
    item_type: Literal["hanzi", "writing", "vocab", "grammar", "nuance"] = "hanzi"
    target_key: str = Field(min_length=1, max_length=120)
    rating: int = Field(ge=1, le=4)
    review_duration_ms: int = Field(default=0, ge=0, le=600_000)
    reviewed_at: datetime | None = None
    hsk_level: int = Field(default=1, ge=1, le=6)


class WritingAttemptRequest(BaseModel):
    """Stroke writing practice attempt."""

    id: str | None = Field(default=None, max_length=64)
    char: str = Field(min_length=1, max_length=8)
    mode: Literal["guided", "ghost", "blind"] = "guided"
    accuracy_score: float = Field(default=100.0, ge=0.0, le=100.0)
    mistakes_count: int = Field(default=0, ge=0, le=100)
    strokes_completed: int = Field(default=1, ge=0, le=50)
    duration_ms: int = Field(default=0, ge=0, le=600_000)


class MandarinAudioRequest(BaseModel):
    """TTS synthesis request for Mandarin drill/word/passage."""

    text: str = Field(min_length=1, max_length=1200)
    voice: str | None = Field(default=None, max_length=64)
    speed: float = Field(default=1.0, ge=0.6, le=1.6)


class SyncQueuedAIRequest(BaseModel):
    """Queued AI request sent cleanly upon desktop reconnect."""

    client_id: str | None = Field(default=None, max_length=64)
    kind: Literal["dissect", "nuance", "compose"]
    text: str | None = Field(default=None, max_length=1500)
    words: list[str] = Field(default_factory=list, max_length=5)
    native_lang: str = Field(default="pt-BR", max_length=16)
    hsk_level: int = Field(default=2, ge=1, le=6)
    fast: bool = False


class SyncReviewLogItem(BaseModel):
    """Client review log entry for batch sync."""

    id: str = Field(min_length=8, max_length=64)
    item_type: Literal["hanzi", "writing", "vocab", "grammar", "nuance"]
    target_key: str = Field(min_length=1, max_length=120)
    rating: int = Field(ge=1, le=4)
    review_duration_ms: int = Field(default=0, ge=0, le=600_000)
    reviewed_at: datetime
    hsk_level: int = Field(default=1, ge=1, le=6)


class SyncWritingAttemptItem(BaseModel):
    """Client stroke writing attempt for batch sync."""

    id: str = Field(min_length=8, max_length=64)
    char: str = Field(min_length=1, max_length=8)
    mode: Literal["guided", "ghost", "blind"] = "guided"
    accuracy_score: float = Field(default=100.0, ge=0.0, le=100.0)
    mistakes_count: int = Field(default=0, ge=0, le=100)
    strokes_completed: int = Field(default=1, ge=0, le=50)
    duration_ms: int = Field(default=0, ge=0, le=600_000)
    created_at: datetime | None = None


class MandarinDeltaSyncRequest(BaseModel):
    """Idempotent batched delta sync request."""

    since: datetime | None = None
    review_logs: list[SyncReviewLogItem] = Field(default_factory=list, max_length=500)
    writing_attempts: list[SyncWritingAttemptItem] = Field(default_factory=list, max_length=500)
    queued_ai_requests: list[SyncQueuedAIRequest] = Field(default_factory=list, max_length=20)


@router.get("/foundations")
async def get_foundations(_user: User = Depends(get_current_user)) -> dict[str, Any]:
    """Return bilingual How Mandarin Works Foundations curriculum."""
    return get_foundations_content()


@router.get("/grammar")
async def list_grammar_rules(
    hsk_level: int | None = Query(default=None, ge=1, le=6),
    category: str | None = Query(default=None),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    """List curated bilingual HSK 1-6 grammar rules."""
    stmt = select(GrammarRule)
    if hsk_level is not None:
        stmt = stmt.where(GrammarRule.hsk_level == hsk_level)
    if category:
        stmt = stmt.where(GrammarRule.category == category.strip().lower())
    rows = db.exec(stmt.order_by(col(GrammarRule.hsk_level), col(GrammarRule.id))).all()
    return [
        {
            "id": r.id,
            "hsk_level": r.hsk_level,
            "category": r.category,
            "title_en": r.title_en,
            "title_pt": r.title_pt,
            "pattern": r.pattern,
            "explanation_en": r.explanation_en,
            "explanation_pt": r.explanation_pt,
            "examples": json.loads(r.examples_json),
            "common_mistakes": json.loads(r.common_mistakes_json),
        }
        for r in rows
    ]


@router.get("/radicals")
async def list_radicals(
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    """List Kangxi radical reference components."""
    rows = db.exec(
        select(RadicalComponent).order_by(col(RadicalComponent.kangxi_number), col(RadicalComponent.radical))
    ).all()
    return [
        {
            "radical": r.radical,
            "kangxi_number": r.kangxi_number,
            "pinyin": r.pinyin,
            "meaning_en": r.meaning_en,
            "meaning_pt": r.meaning_pt,
            "stroke_count": r.stroke_count,
            "example_chars": json.loads(r.example_chars_json),
        }
        for r in rows
    ]


@router.get("/nuances")
async def list_nuance_pairs(
    hsk_level: int | None = Query(default=None, ge=1, le=6),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    """List curated Mandarin nuance & synonym pairs."""
    stmt = select(NuancePair).where(col(NuancePair.user_id).is_(None))
    if hsk_level is not None:
        stmt = stmt.where(col(NuancePair.hsk_level) <= hsk_level)
    rows = db.exec(stmt.order_by(col(NuancePair.hsk_level), col(NuancePair.id))).all()
    return [
        {
            "id": r.id,
            "hsk_level": r.hsk_level,
            "words": json.loads(r.words_json),
            "summary_en": r.summary_en,
            "summary_pt": r.summary_pt,
            "register_notes_en": r.register_notes_en,
            "register_notes_pt": r.register_notes_pt,
            "examples": json.loads(r.examples_json),
        }
        for r in rows
    ]


@router.get("/passages")
async def list_graded_passages(
    hsk_level: int | None = Query(default=None, ge=1, le=6),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    """List curated and user-generated HSK graded reading passages."""
    stmt = select(GradedPassage).where(or_(col(GradedPassage.user_id).is_(None), col(GradedPassage.user_id) == user.id))
    if hsk_level is not None:
        stmt = stmt.where(col(GradedPassage.hsk_level) == hsk_level)
    rows = db.exec(stmt.order_by(col(GradedPassage.hsk_level), col(GradedPassage.created_at).desc())).all()
    return [
        {
            "id": r.id,
            "hsk_level": r.hsk_level,
            "topic": r.topic,
            "title_zh": r.title_zh,
            "title_en": r.title_en,
            "title_pt": r.title_pt,
            "content_simplified": r.content_simplified,
            "content_traditional": r.content_traditional,
            "sentences": json.loads(r.sentences_json),
            "vocab_coverage_pct": r.vocab_coverage_pct,
            "out_of_level_ratio": r.out_of_level_ratio,
            "is_generated": r.is_generated,
        }
        for r in rows
    ]


@router.get("/chars/{char}")
async def get_hanzi_character(
    char: str,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return stroke SVGs, resampled medians, radical, pinyin, and etymology for one Hanzi character."""
    target = char.strip()[:1]
    row = db.get(HanziCharacter, target)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Character not found")
    return {
        "char": row.char,
        "traditional": row.traditional,
        "pinyin": row.pinyin,
        "pinyin_numeric": row.pinyin_numeric,
        "definition": row.definition,
        "radical": row.radical,
        "stroke_count": row.stroke_count,
        "hsk_level": row.hsk_level,
        "decomposition": row.decomposition,
        "etymology": json.loads(row.etymology_json),
        "strokes": json.loads(row.strokes_svg_json),
        "medians": json.loads(row.medians_json),
        "resampled_medians": json.loads(row.resampled_medians_json),
    }


@router.get("/chars/{char}/tree")
async def get_hanzi_radical_tree(
    char: str,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return radical and IDS structural decomposition tree for a character."""
    return build_radical_tree(char, db)


@router.get("/dictionary/search")
async def search_dictionary(
    q: str = Query(min_length=1, max_length=80),
    hsk_level: int | None = Query(default=None, ge=1, le=6),
    limit: int = Query(default=25, ge=1, le=100),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    """Search CC-CEDICT + HSK dictionary by Simplified, Traditional, Pinyin, or English gloss."""
    needle = q.strip()
    like = f"%{needle}%"
    stmt = select(DictionaryEntry).where(
        or_(
            DictionaryEntry.simplified.like(like),  # type: ignore[attr-defined]
            DictionaryEntry.traditional.like(like),  # type: ignore[attr-defined]
            DictionaryEntry.pinyin_numeric.ilike(like),  # type: ignore[attr-defined]
            DictionaryEntry.pinyin_marked.ilike(like),  # type: ignore[attr-defined]
            DictionaryEntry.definitions_json.ilike(like),  # type: ignore[attr-defined]
        )
    )
    if hsk_level is not None:
        stmt = stmt.where(DictionaryEntry.hsk_level == hsk_level)
    rows = db.exec(
        stmt.order_by(col(DictionaryEntry.hsk_level), col(DictionaryEntry.frequency_rank)).limit(limit)
    ).all()
    return [
        {
            "id": r.id,
            "simplified": r.simplified,
            "traditional": r.traditional,
            "pinyin_numeric": r.pinyin_numeric,
            "pinyin_marked": r.pinyin_marked,
            "definitions": json.loads(r.definitions_json),
            "hsk_level": r.hsk_level,
            "pos": json.loads(r.pos_json),
            "frequency_rank": r.frequency_rank,
        }
        for r in rows
    ]


@router.post("/linguistics/analyze")
async def analyze_linguistics(
    payload: LinguisticsAnalyzeRequest,
    _user: User = Depends(get_current_user),
) -> dict[str, Any]:
    """Run offline jieba segmentation, OpenCC conversion, marked/numeric Pinyin, and sandhi rules."""
    return analyze_text_linguistics(payload.text)


@router.get("/strokes/index")
async def get_stroke_index(
    max_hsk_level: int | None = Query(default=None, ge=1, le=6),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    """Export compact resampled stroke matcher index for offline Web/Mobile lookup."""
    return build_stroke_matcher_index(db, max_hsk_level=max_hsk_level)


@router.post("/strokes/match")
async def match_strokes(
    payload: StrokeMatchRequest,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    """Match freehand user strokes against offline geometric DTW stroke index."""
    drawn = [[(float(pt[0]), float(pt[1])) for pt in stroke if len(pt) >= 2] for stroke in payload.strokes]
    candidates = build_stroke_matcher_index(db, max_hsk_level=payload.max_hsk_level)
    return match_freehand_strokes(drawn, candidates, top_k=payload.top_k)


@router.post("/strokes/validate")
async def validate_stroke(
    payload: StrokeValidateRequest,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Validate a single drawn stroke against reference stroke order medians."""
    row = db.get(HanziCharacter, payload.char.strip()[:1])
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Character not found")
    medians = json.loads(row.resampled_medians_json or "[]")
    if payload.stroke_index >= len(medians):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Stroke index out of bounds")
    drawn = [(float(pt[0]), float(pt[1])) for pt in payload.points if len(pt) >= 2]
    target = [(float(pt[0]), float(pt[1])) for pt in medians[payload.stroke_index]]
    return validate_stroke_order(drawn, target)


@router.post("/dissect")
async def ai_dissect_sentence(
    payload: DissectRequest,
    request: Request,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    llm: LLMProvider = Depends(_get_llm),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Run Ollama Interactive Sentence Dissector with SQLite caching."""
    if settings.rate_limit_enabled:
        request.app.state.rate_limiter.check(f"mandarin_ai:{user.id}", limit=30, window_sec=60.0)
    try:
        return await dissect_sentence(
            db,
            llm,
            user_id=user.id,
            text=payload.text,
            native_lang=payload.native_lang,
            hsk_level=payload.hsk_level,
            fast=payload.fast,
            settings=settings,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc


@router.post("/nuance")
async def ai_compare_nuance(
    payload: NuanceRequest,
    request: Request,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    llm: LLMProvider = Depends(_get_llm),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Run Nuance & Usage Comparator checking curated DB pairs before local Ollama."""
    if settings.rate_limit_enabled:
        request.app.state.rate_limiter.check(f"mandarin_ai:{user.id}", limit=30, window_sec=60.0)
    try:
        return await compare_nuance(
            db,
            llm,
            user_id=user.id,
            words=payload.words,
            native_lang=payload.native_lang,
            fast=payload.fast,
            settings=settings,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc


@router.post("/compose")
async def ai_coach_composition(
    payload: ComposeRequest,
    request: Request,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    llm: LLMProvider = Depends(_get_llm),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Run Mandarin Composition Coach returning critique, natural rewrites, and cache."""
    if settings.rate_limit_enabled:
        request.app.state.rate_limiter.check(f"mandarin_ai:{user.id}", limit=30, window_sec=60.0)
    try:
        return await coach_composition(
            db,
            llm,
            user_id=user.id,
            text=payload.text,
            native_lang=payload.native_lang,
            hsk_level=payload.hsk_level,
            fast=payload.fast,
            settings=settings,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc


@router.post("/stories/generate")
async def ai_generate_story(
    payload: StoryGenerateRequest,
    request: Request,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    llm: LLMProvider = Depends(_get_llm),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Generate and validate an HSK-constrained graded Mandarin passage (out_of_level_ratio <= 0.05)."""
    if settings.rate_limit_enabled:
        request.app.state.rate_limiter.check(f"mandarin_ai:{user.id}", limit=30, window_sec=60.0)
    passage = await generate_graded_story(
        db,
        llm,
        user_id=user.id,
        hsk_level=payload.hsk_level,
        topic=payload.topic,
        native_lang=payload.native_lang,
        length_sentences=payload.length_sentences,
        settings=settings,
    )
    return {
        "id": passage.id,
        "hsk_level": passage.hsk_level,
        "topic": passage.topic,
        "title_zh": passage.title_zh,
        "title_en": passage.title_en,
        "title_pt": passage.title_pt,
        "content_simplified": passage.content_simplified,
        "content_traditional": passage.content_traditional,
        "sentences": json.loads(passage.sentences_json),
        "vocab_coverage_pct": passage.vocab_coverage_pct,
        "out_of_level_ratio": passage.out_of_level_ratio,
        "is_generated": passage.is_generated,
    }


@router.get("/review/queue")
async def fsrs_review_queue(
    limit: int = Query(default=20, ge=1, le=100),
    item_type: str | None = Query(default=None),
    hsk_level: int | None = Query(default=None, ge=1, le=6),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    """Return due FSRS study cards for the authenticated user."""
    items = get_review_queue(db, user_id=user.id, limit=limit, item_type=item_type, hsk_level=hsk_level)
    return [row.model_dump(mode="json") for row in items]


@router.post("/review/log")
async def submit_fsrs_review(
    payload: FSRSReviewLogRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Log an FSRS review idempotently and return updated deterministic card state."""
    try:
        item, log_row, inserted = record_review_log(
            db,
            user_id=user.id,
            item_type=payload.item_type,
            target_key=payload.target_key,
            rating=payload.rating,
            review_duration_ms=payload.review_duration_ms,
            log_id=payload.id,
            reviewed_at=payload.reviewed_at,
            hsk_level=payload.hsk_level,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    return {
        "inserted": inserted,
        "log": log_row.model_dump(mode="json"),
        "study_item": item.model_dump(mode="json"),
    }


@router.post("/writing/attempt")
async def record_writing_attempt(
    payload: WritingAttemptRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Record a Hanzi handwriting / blind-recall drill attempt idempotently."""
    if payload.id:
        existing = db.get(WritingAttempt, payload.id)
        if existing is not None:
            if existing.user_id != user.id:
                raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden")
            return {"inserted": False, "attempt": existing.model_dump(mode="json")}

    kwargs: dict[str, Any] = {
        "user_id": user.id,
        "char": payload.char.strip()[:8],
        "mode": payload.mode,
        "accuracy_score": payload.accuracy_score,
        "mistakes_count": payload.mistakes_count,
        "strokes_completed": payload.strokes_completed,
        "duration_ms": payload.duration_ms,
        "created_at": utc_now(),
    }
    if payload.id:
        kwargs["id"] = payload.id
    row = WritingAttempt(**kwargs)
    db.add(row)
    db.commit()
    db.refresh(row)
    return {"inserted": True, "attempt": row.model_dump(mode="json")}


@router.post("/audio")
async def synthesize_mandarin_audio(
    payload: MandarinAudioRequest,
    user: User = Depends(get_current_user),
    tts: TTSProvider = Depends(_get_tts),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Synthesize Mandarin tone-pair, word, or passage audio via app/tts with deterministic caching."""
    audio_store = LocalAudioStore(settings.data_dir)
    voice_key = payload.voice or "zh_default"
    speed_key = f"{payload.speed:.2f}"
    deterministic_id = str(uuid5(NAMESPACE_URL, f"mandarin:{user.id}:{payload.text.strip()}:{voice_key}:{speed_key}"))
    existing_path = audio_store.resolve_owned_audio(user_id=user.id, audio_id=deterministic_id)
    if existing_path is not None:
        return {
            "audio_id": deterministic_id,
            "audio_url": f"/api/audio/{deterministic_id}",
            "cached": True,
            "sha256": hashlib.sha256(existing_path.read_bytes()).hexdigest(),
        }

    chunk = await tts.synthesize(
        payload.text.strip(),
        language="zh",
        voice=payload.voice,
        speed=payload.speed,
    )
    audio_store.save_audio(user_id=user.id, audio_id=deterministic_id, audio_bytes=chunk.wav_bytes)
    return {
        "audio_id": deterministic_id,
        "audio_url": f"/api/audio/{deterministic_id}",
        "voice": chunk.voice,
        "provider": chunk.provider,
        "cached": False,
        "sha256": hashlib.sha256(chunk.wav_bytes).hexdigest(),
    }


def _pack_paths(settings: Settings, tier: Literal["full", "starter"]) -> tuple[Path, Path]:
    pack_dir = settings.data_dir / "mandarin_packs"
    filename = "starter_hsk12.sqlite" if tier == "starter" else "full_mandarin.sqlite"
    db_path = pack_dir / filename
    return db_path, db_path.with_suffix(".manifest.json")


def _ensure_pack(request: Request, settings: Settings, tier: Literal["full", "starter"]) -> tuple[Path, dict[str, Any]]:
    db_path, manifest_path = _pack_paths(settings, tier)
    if db_path.is_file() and manifest_path.is_file():
        manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        return db_path, manifest
    manifest = build_mandarin_pack(request.app.state.engine, db_path, tier=tier)
    return db_path, manifest


@router.get("/offline-pack/manifest")
async def get_offline_pack_manifest(
    request: Request,
    tier: Literal["full", "starter"] = Query(default="full"),
    _user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Return offline SQLite pack metadata (version, schema_version, sha256, size_bytes, etag)."""
    _, manifest = _ensure_pack(request, settings, tier)
    return manifest


@router.get("/offline-pack", response_model=None)
async def download_offline_pack(
    request: Request,
    tier: Literal["full", "starter"] = Query(default="full"),
    if_none_match: str | None = Header(default=None),
    _user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> Response:
    """Download checksummed offline SQLite bundle supporting HTTP ETag / 304 Not Modified."""
    db_path, manifest = _ensure_pack(request, settings, tier)
    etag = str(manifest["etag"])
    if if_none_match and (if_none_match.strip() == etag or if_none_match.strip('"') == manifest["sha256"]):
        return Response(status_code=status.HTTP_304_NOT_MODIFIED, headers={"ETag": etag})
    return FileResponse(
        path=db_path,
        media_type="application/vnd.sqlite3",
        filename=str(manifest["filename"]),
        headers={
            "ETag": etag,
            "X-SpeakOn-Pack-Sha256": str(manifest["sha256"]),
            "X-SpeakOn-Pack-Version": str(manifest["version"]),
        },
    )


@router.post("/sync")
async def delta_sync(
    payload: MandarinDeltaSyncRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    llm: LLMProvider = Depends(_get_llm),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Idempotently sync client FSRS logs, writing attempts, and queued AI requests."""
    try:
        return await sync_mandarin_delta(
            db,
            llm,
            user_id=user.id,
            payload=payload.model_dump(mode="json"),
            settings=settings,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
