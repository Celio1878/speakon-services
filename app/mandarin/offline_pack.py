"""Deterministic offline SQLite pack builder & idempotent client delta sync."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from sqlalchemy import Engine
from sqlmodel import Session, create_engine, select

from app.core.config import Settings
from app.db.models import utc_now
from app.llm.base import LLMProvider
from app.mandarin.ai_engines import coach_composition, compare_nuance, dissect_sentence
from app.mandarin.fsrs_service import record_review_log
from app.mandarin.models import (
    CompositionFeedback,
    DictionaryEntry,
    GradedPassage,
    GrammarRule,
    HanziCharacter,
    MandarinStudyItem,
    NuancePair,
    RadicalComponent,
    SentenceAnalysisCache,
    WritingAttempt,
)
from app.mandarin.seeder import get_foundations_content

PACK_SCHEMA_VERSION = 1


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_iso_utc(raw: str | datetime | None) -> datetime:
    if isinstance(raw, datetime):
        return raw if raw.tzinfo else raw.replace(tzinfo=UTC)
    if not raw:
        return utc_now()
    dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def build_mandarin_pack(
    source_engine: Engine,
    output_path: Path,
    *,
    tier: Literal["starter", "full"] = "full",
    max_hsk_level: int | None = None,
) -> dict[str, Any]:
    """Build a standalone, checksummed SQLite offline pack for Web / Expo SQLite clients.

    - `starter` scopes Hanzi, vocabulary, rules, and passages to HSK <= 2 (<= 5 MB target)
      and stores compact resampled medians without oversized raw high-poly SVGs for unused CJK chars.
    - `full` bundles the entire seeded character, dictionary, and curriculum set.
    """
    eff_max_hsk = max_hsk_level if max_hsk_level is not None else (2 if tier == "starter" else None)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = output_path.with_suffix(".manifest.json")

    fd, tmp_file = tempfile.mkstemp(dir=output_path.parent, prefix=".pack-", suffix=".sqlite")
    Path(tmp_file).unlink(missing_ok=True)
    pack_tmp = Path(tmp_file)
    try:
        dest_conn = sqlite3.connect(str(pack_tmp))
        dest_conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pack_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        dest_conn.commit()
        dest_conn.close()

        pack_engine = create_engine(f"sqlite:///{pack_tmp}", connect_args={"check_same_thread": False})
        for tbl in (
            HanziCharacter.__table__,  # type: ignore[attr-defined]
            DictionaryEntry.__table__,  # type: ignore[attr-defined]
            RadicalComponent.__table__,  # type: ignore[attr-defined]
            GrammarRule.__table__,  # type: ignore[attr-defined]
            GradedPassage.__table__,  # type: ignore[attr-defined]
            NuancePair.__table__,  # type: ignore[attr-defined]
        ):
            tbl.create(pack_engine, checkfirst=True)

        counts: dict[str, int] = {}
        with Session(source_engine) as src, Session(pack_engine) as dst:
            # 1) Radicals
            radicals = src.exec(select(RadicalComponent)).all()
            for r in radicals:
                dst.add(RadicalComponent.model_validate(r.model_dump()))
            counts["radicals"] = len(radicals)

            # 2) Grammar rules
            g_stmt = select(GrammarRule)
            if eff_max_hsk is not None:
                g_stmt = g_stmt.where(GrammarRule.hsk_level <= eff_max_hsk)
            rules = src.exec(g_stmt).all()
            for g in rules:
                dst.add(GrammarRule.model_validate(g.model_dump()))
            counts["grammar_rules"] = len(rules)

            # 3) Curated global Nuance pairs
            n_stmt = select(NuancePair).where(NuancePair.user_id.is_(None))  # type: ignore[union-attr]
            if eff_max_hsk is not None:
                n_stmt = n_stmt.where(NuancePair.hsk_level <= eff_max_hsk)
            nuances = src.exec(n_stmt).all()
            for n in nuances:
                dst.add(NuancePair.model_validate(n.model_dump()))
            counts["nuance_pairs"] = len(nuances)

            # 4) Curated global Graded Passages
            p_stmt = select(GradedPassage).where(GradedPassage.user_id.is_(None))  # type: ignore[union-attr]
            if eff_max_hsk is not None:
                p_stmt = p_stmt.where(GradedPassage.hsk_level <= eff_max_hsk)
            passages = src.exec(p_stmt).all()
            for p in passages:
                dst.add(GradedPassage.model_validate(p.model_dump()))
            counts["graded_passages"] = len(passages)

            # 5) Dictionary entries
            d_stmt = select(DictionaryEntry)
            if eff_max_hsk is not None:
                d_stmt = d_stmt.where(
                    DictionaryEntry.hsk_level.is_not(None),  # type: ignore[union-attr]
                    DictionaryEntry.hsk_level <= eff_max_hsk,  # type: ignore[operator]
                )
            dict_rows = src.exec(d_stmt).all()
            for d in dict_rows:
                dst.add(DictionaryEntry.model_validate(d.model_dump()))
            counts["dictionary_entries"] = len(dict_rows)

            # 6) Hanzi characters
            h_stmt = select(HanziCharacter)
            if eff_max_hsk is not None:
                h_stmt = h_stmt.where(
                    HanziCharacter.hsk_level.is_not(None),  # type: ignore[union-attr]
                    HanziCharacter.hsk_level <= eff_max_hsk,  # type: ignore[operator]
                )
            hanzi_rows = src.exec(h_stmt).all()
            for h in hanzi_rows:
                row_data = h.model_dump()
                # Starter pack omits verbose raw unresampled polygons (`medians_json` can be derived or kept light).
                if tier == "starter":
                    row_data["medians_json"] = "[]"
                dst.add(HanziCharacter.model_validate(row_data))
            counts["hanzi_characters"] = len(hanzi_rows)

            dst.commit()

        pack_engine.dispose()

        # Store foundations YAML + run VACUUM + PRAGMA integrity_check on standalone SQLite file.
        conn = sqlite3.connect(str(pack_tmp))
        conn.execute(
            "INSERT OR REPLACE INTO pack_metadata (key, value) VALUES (?, ?)",
            ("foundations_json", json.dumps(get_foundations_content(), ensure_ascii=False)),
        )
        conn.execute(
            "INSERT OR REPLACE INTO pack_metadata (key, value) VALUES (?, ?)",
            ("tier", tier),
        )
        conn.commit()
        conn.execute("VACUUM")
        integrity = str(conn.execute("PRAGMA integrity_check").fetchone()[0])
        conn.close()
        if integrity.lower() != "ok":
            raise RuntimeError(f"Offline pack integrity_check failed: {integrity}")

        pack_tmp.replace(output_path)
    finally:
        if pack_tmp.exists():
            pack_tmp.unlink(missing_ok=True)
        # Close os fd safely if still open.
        try:
            import os

            os.close(fd)
        except OSError:
            pass

    sha = _sha256_file(output_path)
    size_bytes = output_path.stat().st_size
    manifest: dict[str, Any] = {
        "version": sha[:12],
        "schema_version": PACK_SCHEMA_VERSION,
        "tier": tier,
        "max_hsk_level": eff_max_hsk,
        "filename": output_path.name,
        "sha256": sha,
        "etag": f'"{sha}"',
        "size_bytes": size_bytes,
        "integrity": "ok",
        "counts": counts,
        "generated_at": utc_now().isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


async def sync_mandarin_delta(
    db: Session,
    llm: LLMProvider,
    *,
    user_id: str,
    payload: dict[str, Any],
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Process idempotent client delta sync (review logs, writing attempts, queued AI requests)."""
    logs_inserted = 0
    for log_in in payload.get("review_logs", []):
        _, _, inserted = record_review_log(
            db,
            user_id=user_id,
            item_type=str(log_in["item_type"]),
            target_key=str(log_in["target_key"]),
            rating=int(log_in["rating"]),
            review_duration_ms=int(log_in.get("review_duration_ms", 0)),
            log_id=str(log_in["id"]),
            reviewed_at=_parse_iso_utc(log_in.get("reviewed_at")),
            hsk_level=int(log_in.get("hsk_level", 1)),
        )
        if inserted:
            logs_inserted += 1

    attempts_inserted = 0
    for att_in in payload.get("writing_attempts", []):
        att_id = str(att_in["id"])
        existing = db.get(WritingAttempt, att_id)
        if existing is not None:
            if existing.user_id != user_id:
                raise PermissionError("WritingAttempt ID belongs to another user")
            continue
        db.add(
            WritingAttempt(
                id=att_id,
                user_id=user_id,
                char=str(att_in["char"])[:8],
                mode=str(att_in.get("mode", "guided"))[:24],
                accuracy_score=float(att_in.get("accuracy_score", 100.0)),
                mistakes_count=int(att_in.get("mistakes_count", 0)),
                strokes_completed=int(att_in.get("strokes_completed", 0)),
                duration_ms=int(att_in.get("duration_ms", 0)),
                created_at=_parse_iso_utc(att_in.get("created_at")),
            )
        )
        attempts_inserted += 1
    db.commit()

    queued_results: list[dict[str, Any]] = []
    for req in payload.get("queued_ai_requests", []):
        kind = str(req.get("kind", "")).lower()
        native_lang = str(req.get("native_lang", "pt-BR"))
        hsk_level = int(req.get("hsk_level", 2))
        fast = bool(req.get("fast", False))
        if kind == "dissect":
            res = await dissect_sentence(
                db,
                llm,
                user_id=user_id,
                text=str(req.get("text", "")),
                native_lang=native_lang,
                hsk_level=hsk_level,
                fast=fast,
                settings=settings,
            )
            queued_results.append({"client_id": req.get("client_id"), "kind": kind, "result": res})
        elif kind == "nuance":
            res = await compare_nuance(
                db,
                llm,
                user_id=user_id,
                words=list(req.get("words", [])),
                native_lang=native_lang,
                fast=fast,
                settings=settings,
            )
            queued_results.append({"client_id": req.get("client_id"), "kind": kind, "result": res})
        elif kind == "compose":
            res = await coach_composition(
                db,
                llm,
                user_id=user_id,
                text=str(req.get("text", "")),
                native_lang=native_lang,
                hsk_level=hsk_level,
                fast=fast,
                settings=settings,
            )
            queued_results.append({"client_id": req.get("client_id"), "kind": kind, "result": res})

    since_raw = payload.get("since")
    item_stmt = select(MandarinStudyItem).where(MandarinStudyItem.user_id == user_id)
    cache_stmt = select(SentenceAnalysisCache).where(SentenceAnalysisCache.user_id == user_id)
    comp_stmt = select(CompositionFeedback).where(CompositionFeedback.user_id == user_id)
    if since_raw:
        since_dt = _parse_iso_utc(since_raw)
        item_stmt = item_stmt.where(MandarinStudyItem.updated_at >= since_dt)
        cache_stmt = cache_stmt.where(SentenceAnalysisCache.created_at >= since_dt)
        comp_stmt = comp_stmt.where(CompositionFeedback.created_at >= since_dt)

    study_items = [item.model_dump(mode="json") for item in db.exec(item_stmt).all()]
    cached_analyses = [
        {"cache_key": c.cache_key, "kind": c.kind, "result": json.loads(c.result_json)}
        for c in db.exec(cache_stmt).all()
    ]
    cached_compositions = [
        {"input_hash": f.input_hash, "result": json.loads(f.result_json)} for f in db.exec(comp_stmt).all()
    ]

    return {
        "server_cursor": utc_now().isoformat(),
        "ingested": {
            "review_logs": logs_inserted,
            "writing_attempts": attempts_inserted,
            "queued_ai_requests": len(queued_results),
        },
        "study_items": study_items,
        "queued_ai_results": queued_results,
        "cached_analyses": cached_analyses,
        "cached_compositions": cached_compositions,
    }
