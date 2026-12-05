"""Deterministic idempotent seeders for Mandarin YAML curriculum & open-source datasets."""

from __future__ import annotations

import gzip
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import yaml
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlmodel import Session

from app.mandarin.linguistics import convert_script, numeric_syllable_to_marked, to_marked_pinyin, to_numeric_pinyin
from app.mandarin.models import (
    DictionaryEntry,
    GradedPassage,
    GrammarRule,
    HanziCharacter,
    NuancePair,
    RadicalComponent,
)
from app.mandarin.strokes import prepare_reference_medians

CONTENT_DIR = Path(__file__).resolve().parent / "content"
_CEDICT_LINE_RE = re.compile(r"^(\S+)\s+(\S+)\s+\[([^\]]+)\]\s+/(.+)/\s*$")


def _upsert_rows(db: Session, model_cls: Any, rows: list[Any], *, pk_cols: list[str], batch_size: int = 200) -> None:
    """Perform fast SQLite upsert or portable ORM merge across row batches."""
    if not rows:
        return
    bind = db.get_bind()
    if bind is not None and bind.dialect.name == "sqlite":
        table = model_cls.__table__
        update_cols = [col.name for col in table.columns if col.name not in pk_cols]
        for idx in range(0, len(rows), batch_size):
            batch = [row.model_dump() for row in rows[idx : idx + batch_size]]
            stmt = sqlite_insert(table).values(batch)
            stmt = stmt.on_conflict_do_update(
                index_elements=pk_cols,
                set_={col: getattr(stmt.excluded, col) for col in update_cols},
            )
            db.exec(stmt)
        db.flush()
    else:
        for row in rows:
            db.merge(row)
        db.flush()


def _load_yaml(filename: str) -> dict[str, Any]:
    path = CONTENT_DIR / filename
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        return {}
    return loaded


@lru_cache(maxsize=1)
def get_foundations_content() -> dict[str, Any]:
    """Load the original bilingual Foundations YAML curriculum."""
    return _load_yaml("foundations.yaml")


def _parse_hsk_level(levels: list[str]) -> int | None:
    best_old: int | None = None
    best_new: int | None = None
    for raw in levels:
        text = str(raw).strip().lower()
        if text.startswith("old-"):
            try:
                val = int(text.split("-", 1)[1])
                if 1 <= val <= 6:
                    best_old = val if best_old is None else min(best_old, val)
            except ValueError:
                pass
        elif text.startswith("new-"):
            try:
                val = int(text.split("-", 1)[1])
                if 1 <= val <= 6:
                    best_new = val if best_new is None else min(best_new, val)
            except ValueError:
                pass
    return best_old if best_old is not None else best_new


def _cedict_pinyin_to_marked(numeric_block: str) -> str:
    return " ".join(numeric_syllable_to_marked(tok) for tok in numeric_block.split())


def seed_mandarin_curriculum(db: Session) -> dict[str, int]:
    """Idempotently upsert bilingual radicals, grammar rules, nuance pairs, and graded passages."""
    counts = {"radicals": 0, "grammar_rules": 0, "nuance_pairs": 0, "graded_passages": 0}

    rad_yaml = _load_yaml("radicals.yaml")
    for item in rad_yaml.get("radicals", []):
        row = RadicalComponent(
            radical=str(item["radical"]),
            kangxi_number=int(item["kangxi_number"]),
            pinyin=str(item.get("pinyin", "")),
            meaning_en=str(item["meaning_en"]),
            meaning_pt=str(item["meaning_pt"]),
            stroke_count=int(item.get("stroke_count", 1)),
            example_chars_json=json.dumps(item.get("example_chars", []), ensure_ascii=False),
        )
        db.merge(row)
        counts["radicals"] += 1

    grammar_yaml = _load_yaml("grammar_rules.yaml")
    for item in grammar_yaml.get("rules", []):
        row_g = GrammarRule(
            id=str(item["id"]),
            hsk_level=int(item.get("hsk_level", 1)),
            category=str(item.get("category", "syntax")),
            title_en=str(item["title_en"]),
            title_pt=str(item["title_pt"]),
            pattern=str(item["pattern"]),
            explanation_en=str(item["explanation_en"]),
            explanation_pt=str(item["explanation_pt"]),
            examples_json=json.dumps(item.get("examples", []), ensure_ascii=False),
            common_mistakes_json=json.dumps(item.get("common_mistakes", []), ensure_ascii=False),
        )
        db.merge(row_g)
        counts["grammar_rules"] += 1

    nuance_yaml = _load_yaml("nuance_pairs.yaml")
    for item in nuance_yaml.get("pairs", []):
        row_n = NuancePair(
            id=str(item["id"]),
            user_id=None,
            words_json=json.dumps(item.get("words", []), ensure_ascii=False),
            hsk_level=int(item.get("hsk_level", 2)),
            summary_en=str(item.get("summary_en", "")),
            summary_pt=str(item.get("summary_pt", "")),
            register_notes_en=str(item.get("register_notes_en", "")),
            register_notes_pt=str(item.get("register_notes_pt", "")),
            examples_json=json.dumps(item.get("examples", []), ensure_ascii=False),
            payload_json=json.dumps(item, ensure_ascii=False),
        )
        db.merge(row_n)
        counts["nuance_pairs"] += 1

    passages_yaml = _load_yaml("graded_passages.yaml")
    for item in passages_yaml.get("passages", []):
        sentences = item.get("sentences", [])
        simp = "\n".join(str(s.get("simplified", "")) for s in sentences)
        trad = "\n".join(str(s.get("traditional", "")) for s in sentences)
        row_p = GradedPassage(
            id=str(item["id"]),
            user_id=None,
            hsk_level=int(item.get("hsk_level", 1)),
            topic=str(item.get("topic", "daily life")),
            title_zh=str(item["title_zh"]),
            title_en=str(item["title_en"]),
            title_pt=str(item["title_pt"]),
            content_simplified=simp,
            content_traditional=trad,
            sentences_json=json.dumps(sentences, ensure_ascii=False),
            vocab_coverage_pct=100.0,
            out_of_level_ratio=0.0,
            is_generated=False,
        )
        db.merge(row_p)
        counts["graded_passages"] += 1

    db.commit()
    return counts


def seed_mandarin_datasets(
    db: Session,
    datasets_dir: Path,
    *,
    cedict_limit: int | None = None,
) -> dict[str, int]:
    """Deterministically seed Make Me a Hanzi, HSK 1-6 vocabulary, and CC-CEDICT into SQLite."""
    dict_path = datasets_dir / "makemeahanzi_dictionary.txt"
    gfx_path = datasets_dir / "makemeahanzi_graphics.txt"
    hsk_path = datasets_dir / "complete_hsk.json"
    cedict_path = datasets_dir / "cedict_1_0_ts_utf-8_mdbg.txt.gz"

    # 1) Index graphics by character cleanly.
    graphics_by_char: dict[str, dict[str, Any]] = {}
    if gfx_path.is_file():
        with gfx_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                obj = json.loads(line)
                ch = str(obj.get("character", ""))
                if ch:
                    graphics_by_char[ch] = obj

    # 2) Build character-level HSK map & dictionary entries from complete-hsk-vocabulary.
    char_hsk_map: dict[str, int] = {}
    hsk_entries: dict[str, dict[str, Any]] = {}
    dict_rows: list[DictionaryEntry] = []
    if hsk_path.is_file():
        hsk_items = json.loads(hsk_path.read_text(encoding="utf-8"))
        for item in hsk_items:
            hsk_level = _parse_hsk_level(list(item.get("level", [])))
            simp = str(item.get("simplified", "")).strip()
            if not simp:
                continue
            freq = int(item["frequency"]) if item.get("frequency") is not None else None
            pos_list = list(item.get("pos", []))
            if hsk_level is not None:
                for ch in simp:
                    if "\u4e00" <= ch <= "\u9fff":
                        prev = char_hsk_map.get(ch)
                        char_hsk_map[ch] = hsk_level if prev is None else min(prev, hsk_level)
                hsk_entries[simp] = {
                    "hsk_level": hsk_level,
                    "frequency": freq,
                    "pos": pos_list,
                }
            for form_idx, form in enumerate(item.get("forms", [])):
                trad = str(form.get("traditional", "") or convert_script(simp, "s2t"))
                trans = form.get("transcriptions", {})
                py_marked = str(trans.get("pinyin", "")).strip() or to_marked_pinyin(simp)
                py_num = str(trans.get("numeric", "")).strip() or to_numeric_pinyin(simp)
                meanings = [str(m) for m in form.get("meanings", [])]
                det_id = str(uuid5(NAMESPACE_URL, f"hsk:{simp}:{trad}:{py_num}:{form_idx}"))
                dict_rows.append(
                    DictionaryEntry(
                        id=det_id,
                        simplified=simp,
                        traditional=trad,
                        pinyin_numeric=py_num,
                        pinyin_marked=py_marked,
                        definitions_json=json.dumps(meanings, ensure_ascii=False),
                        hsk_level=hsk_level,
                        pos_json=json.dumps(pos_list, ensure_ascii=False),
                        frequency_rank=freq,
                    )
                )

    # 3) Upsert HanziCharacter rows combining dictionary + graphics + HSK level.
    hanzi_count = 0
    if dict_path.is_file():
        batch: list[HanziCharacter] = []
        with dict_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                obj = json.loads(line)
                ch = str(obj.get("character", ""))
                if not ch:
                    continue
                gfx = graphics_by_char.get(ch, {})
                strokes = list(gfx.get("strokes", []))
                raw_medians = list(gfx.get("medians", []))
                resampled = prepare_reference_medians(raw_medians, n_points=16) if raw_medians else []
                py_list = [str(p) for p in obj.get("pinyin", []) if str(p).strip()]
                py_joined = ", ".join(py_list)
                trad = convert_script(ch, "s2t")
                batch.append(
                    HanziCharacter(
                        char=ch,
                        traditional=trad if trad != ch else ch,
                        pinyin=py_joined,
                        pinyin_numeric=to_numeric_pinyin(ch),
                        definition=str(obj.get("definition", "")),
                        radical=str(obj.get("radical", "")),
                        stroke_count=len(strokes),
                        hsk_level=char_hsk_map.get(ch),
                        decomposition=str(obj.get("decomposition", "？")),
                        etymology_json=json.dumps(obj.get("etymology", {}), ensure_ascii=False),
                        strokes_svg_json=json.dumps(strokes, ensure_ascii=False),
                        medians_json=json.dumps(raw_medians, ensure_ascii=False),
                        resampled_medians_json=json.dumps(resampled, ensure_ascii=False),
                    )
                )
                hanzi_count += 1
                if len(batch) >= 500:
                    _upsert_rows(db, HanziCharacter, batch, pk_cols=["char"], batch_size=200)
                    batch.clear()
        _upsert_rows(db, HanziCharacter, batch, pk_cols=["char"], batch_size=200)
        db.commit()

    # 4) Parse CC-CEDICT and add non-duplicate entries / enrich dictionary lookup.
    cedict_seen: set[tuple[str, str, str]] = {
        (d.simplified, d.traditional, d.pinyin_numeric.lower()) for d in dict_rows
    }
    cedict_added = 0
    if cedict_path.is_file():
        with gzip.open(cedict_path, "rt", encoding="utf-8", errors="replace") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                match = _CEDICT_LINE_RE.match(line)
                if not match:
                    continue
                trad, simp, py_num, defs_raw = match.groups()
                key = (simp, trad, py_num.lower())
                if key in cedict_seen:
                    continue
                cedict_seen.add(key)
                hsk_meta = hsk_entries.get(simp, {})
                det_id = str(uuid5(NAMESPACE_URL, f"cedict:{simp}:{trad}:{py_num}:{cedict_added}"))
                defs = [part.strip() for part in defs_raw.split("/") if part.strip()]
                dict_rows.append(
                    DictionaryEntry(
                        id=det_id,
                        simplified=simp,
                        traditional=trad,
                        pinyin_numeric=py_num,
                        pinyin_marked=_cedict_pinyin_to_marked(py_num),
                        definitions_json=json.dumps(defs, ensure_ascii=False),
                        hsk_level=hsk_meta.get("hsk_level"),
                        pos_json=json.dumps(hsk_meta.get("pos", []), ensure_ascii=False),
                        frequency_rank=hsk_meta.get("frequency"),
                    )
                )
                cedict_added += 1
                if cedict_limit is not None and cedict_added >= cedict_limit:
                    break

    _upsert_rows(db, DictionaryEntry, dict_rows, pk_cols=["id"], batch_size=500)
    db.commit()

    return {
        "hanzi_characters": hanzi_count,
        "dictionary_entries": len(dict_rows),
        "cedict_added": cedict_added,
    }
