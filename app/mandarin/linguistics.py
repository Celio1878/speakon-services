"""Deterministic offline Mandarin Chinese linguistic services (jieba, pypinyin, OpenCC, sandhi, IDS)."""

from __future__ import annotations

import json
import logging
import re
import warnings
from functools import lru_cache
from typing import Any, Literal

from pypinyin import Style, lazy_pinyin
from sqlmodel import Session

from app.mandarin.models import HanziCharacter, RadicalComponent

_CJK_CHAR_RE = re.compile(r"^[\u4e00-\u9fff]$")
_IDS_ARITY: dict[str, int] = {
    "⿰": 2,
    "⿱": 2,
    "⿲": 3,
    "⿳": 3,
    "⿴": 2,
    "⿵": 2,
    "⿶": 2,
    "⿷": 2,
    "⿸": 2,
    "⿹": 2,
    "⿺": 2,
    "⿻": 2,
}
_VOWEL_TONES: dict[str, tuple[str, int]] = {
    "ā": ("a", 1),
    "á": ("a", 2),
    "ǎ": ("a", 3),
    "à": ("a", 4),
    "ē": ("e", 1),
    "é": ("e", 2),
    "ě": ("e", 3),
    "è": ("e", 4),
    "ī": ("i", 1),
    "í": ("i", 2),
    "ǐ": ("i", 3),
    "ì": ("i", 4),
    "ō": ("o", 1),
    "ó": ("o", 2),
    "ǒ": ("o", 3),
    "ò": ("o", 4),
    "ū": ("u", 1),
    "ú": ("u", 2),
    "ǔ": ("u", 3),
    "ù": ("u", 4),
    "ǖ": ("ü", 1),
    "ǘ": ("ü", 2),
    "ǚ": ("ü", 3),
    "ǜ": ("ü", 4),
}
_MARK_TABLE: dict[str, tuple[str, str, str, str]] = {
    "a": ("ā", "á", "ǎ", "à"),
    "e": ("ē", "é", "ě", "è"),
    "i": ("ī", "í", "ǐ", "ì"),
    "o": ("ō", "ó", "ǒ", "ò"),
    "u": ("ū", "ú", "ǔ", "ù"),
    "ü": ("ǖ", "ǘ", "ǚ", "ǜ"),
}


@lru_cache(maxsize=1)
def _get_jieba() -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        import jieba

        jieba.setLogLevel(logging.WARNING)
    return jieba


@lru_cache(maxsize=4)
def _get_opencc(config_name: str) -> Any:
    import opencc

    return opencc.OpenCC(config_name)


def segment_chinese(text: str) -> list[str]:
    """Segment Mandarin Chinese text deterministically using jieba."""
    cleaned = text.strip()
    if not cleaned:
        return []
    jb = _get_jieba()
    return [tok for tok in jb.lcut(cleaned) if tok.strip()]


def convert_script(text: str, mode: Literal["s2t", "t2s"] = "s2t") -> str:
    """Convert Mandarin text between Simplified and Traditional scripts using OpenCC."""
    if not text:
        return text
    converter = _get_opencc("s2t" if mode == "s2t" else "t2s")
    return str(converter.convert(text))


def to_marked_pinyin(text: str) -> str:
    """Convert Mandarin text to space-delimited tone-marked Pinyin."""
    if not text.strip():
        return ""
    tokens = lazy_pinyin(text.strip(), style=Style.TONE, errors="default")
    return " ".join(tok.strip() for tok in tokens if tok.strip())


def to_numeric_pinyin(text: str) -> str:
    """Convert Mandarin text to space-delimited numeric-tone Pinyin."""
    if not text.strip():
        return ""
    tokens = lazy_pinyin(text.strip(), style=Style.TONE3, errors="default")
    return " ".join(tok.strip() for tok in tokens if tok.strip())


def numeric_syllable_to_marked(syllable: str) -> str:
    """Convert a numeric-tone syllable (e.g. 'ni3', 'lv4', 'u:4') into tone-marked form."""
    raw = syllable.strip()
    if not raw or not raw[-1].isdigit():
        return raw.replace("v", "ü").replace("u:", "ü")
    tone = int(raw[-1])
    base = raw[:-1].replace("u:", "ü").replace("v", "ü")
    if tone < 1 or tone > 4:
        return base

    # Pinyin tone-placement priority: a, o, e; otherwise iu/ui marks the 2nd vowel; else i/u/ü.
    target_idx = -1
    lower = base.lower()
    for ch in ("a", "o", "e"):
        pos = lower.find(ch)
        if pos != -1:
            target_idx = pos
            break
    if target_idx == -1:
        iu_pos = lower.find("iu")
        ui_pos = lower.find("ui")
        if iu_pos != -1:
            target_idx = iu_pos + 1
        elif ui_pos != -1:
            target_idx = ui_pos + 1
        else:
            for idx, ch in enumerate(lower):
                if ch in ("i", "u", "ü"):
                    target_idx = idx
                    break
    if target_idx == -1:
        return base

    orig = base[target_idx]
    is_upper = orig.isupper()
    table = _MARK_TABLE.get(orig.lower())
    if table is None:
        return base
    marked = table[tone - 1]
    if is_upper:
        marked = marked.upper()
    return base[:target_idx] + marked + base[target_idx + 1 :]


def extract_tone(marked_syllable: str) -> int:
    """Return tone number 1-4 (or 0 for neutral/non-toned)."""
    for ch in marked_syllable:
        if ch in _VOWEL_TONES:
            return _VOWEL_TONES[ch][1]
    return 0


def _re_tone_syllable(base_marked: str, new_tone: int) -> str:
    stripped = "".join(_VOWEL_TONES[ch][0] if ch in _VOWEL_TONES else ch for ch in base_marked)
    return numeric_syllable_to_marked(f"{stripped}{new_tone if new_tone in (1, 2, 3, 4) else 5}")


def apply_tone_sandhi(text: str) -> list[dict[str, Any]]:
    """Apply standard Mandarin tone sandhi rules (3rd tone, 不, 一) over segmented tokens."""
    segments = segment_chinese(text)
    entries: list[dict[str, Any]] = []

    char_cursor = 0
    for seg_idx, seg in enumerate(segments):
        seg_pinyin = lazy_pinyin(seg, style=Style.TONE, errors="default")
        chars = list(seg)
        if len(seg_pinyin) != len(chars):
            seg_pinyin = [lazy_pinyin(ch, style=Style.TONE, errors="default")[0] for ch in chars]
        for ch_idx, ch in enumerate(chars):
            is_cjk = bool(_CJK_CHAR_RE.match(ch))
            base_py = seg_pinyin[ch_idx] if ch_idx < len(seg_pinyin) else ch
            if ch == "不":
                base_py = "bù"
            elif ch == "一":
                base_py = "yī"
            base_tone = extract_tone(base_py) if is_cjk else 0
            entries.append(
                {
                    "index": char_cursor,
                    "char": ch,
                    "segment": seg,
                    "seg_idx": seg_idx,
                    "is_cjk": is_cjk,
                    "base_pinyin": base_py,
                    "base_tone": base_tone,
                    "spoken_pinyin": base_py,
                    "spoken_tone": base_tone,
                    "sandhi_rule": None,
                }
            )
            char_cursor += 1

    # 1) 不 (bù -> bú before Tone 4) and 一 (yī -> yí before Tone 4; yì before Tone 1/2/3).
    cjk_indices = [idx for idx, item in enumerate(entries) if item["is_cjk"]]
    for pos, idx in enumerate(cjk_indices):
        cur = entries[idx]
        nxt = entries[cjk_indices[pos + 1]] if pos + 1 < len(cjk_indices) else None
        if cur["char"] == "不" and nxt is not None and nxt["base_tone"] == 4:
            cur["spoken_tone"] = 2
            cur["spoken_pinyin"] = _re_tone_syllable(cur["base_pinyin"], 2)
            cur["sandhi_rule"] = "bu_tone4_to_2"
        elif cur["char"] == "一" and nxt is not None:
            # Skip ordinal 'first' prefixes like 第一 / 初一 or final isolated '一'.
            prev = entries[cjk_indices[pos - 1]] if pos > 0 else None
            if prev is not None and prev["char"] in ("第", "初"):
                continue
            if nxt["base_tone"] == 4:
                cur["spoken_tone"] = 2
                cur["spoken_pinyin"] = _re_tone_syllable(cur["base_pinyin"], 2)
                cur["sandhi_rule"] = "yi_tone4_to_2"
            elif nxt["base_tone"] in (1, 2, 3):
                cur["spoken_tone"] = 4
                cur["spoken_pinyin"] = _re_tone_syllable(cur["base_pinyin"], 4)
                cur["sandhi_rule"] = "yi_tone123_to_4"

    # 2) Third-tone sandhi right-to-left over contiguous 3rd-tone spans inside a clause.
    n = len(entries)
    i = 0
    while i < n:
        if not (entries[i]["is_cjk"] and entries[i]["spoken_tone"] == 3):
            i += 1
            continue
        j = i
        while j + 1 < n and entries[j + 1]["is_cjk"] and entries[j + 1]["spoken_tone"] == 3:
            j += 1
        span_len = j - i + 1
        if span_len >= 2:
            # Keep final syllable of the contiguous Tone-3 span in Tone 3, turn preceding ones Tone 2.
            for k in range(i, j):
                entries[k]["spoken_tone"] = 2
                entries[k]["spoken_pinyin"] = _re_tone_syllable(entries[k]["base_pinyin"], 2)
                entries[k]["sandhi_rule"] = "third_tone_sandhi"
        i = j + 1

    return entries


def analyze_text_linguistics(text: str) -> dict[str, Any]:
    """Run offline segmentation, OpenCC conversion, marked/numeric Pinyin, and sandhi analysis."""
    simplified = convert_script(text.strip(), "t2s")
    traditional = convert_script(simplified, "s2t")
    segments = segment_chinese(text.strip())
    sandhi = apply_tone_sandhi(text.strip())
    return {
        "input": text.strip(),
        "simplified": simplified,
        "traditional": traditional,
        "segments": segments,
        "pinyin_marked": to_marked_pinyin(text.strip()),
        "pinyin_numeric": to_numeric_pinyin(text.strip()),
        "spoken_pinyin": " ".join(entry["spoken_pinyin"] for entry in sandhi if entry["char"].strip()),
        "syllables": sandhi,
    }


def _parse_ids_tokens(ids: str) -> tuple[dict[str, Any], int]:
    """Parse Ideographic Description Sequence string recursively."""
    if not ids:
        return {"symbol": "？", "children": []}, 0

    def _rec(pos: int) -> tuple[dict[str, Any], int]:
        if pos >= len(ids):
            return {"symbol": "？", "children": []}, pos
        ch = ids[pos]
        if ch in _IDS_ARITY:
            arity = _IDS_ARITY[ch]
            children: list[dict[str, Any]] = []
            cursor = pos + 1
            for _ in range(arity):
                node, cursor = _rec(cursor)
                children.append(node)
            return {"operator": ch, "children": children}, cursor
        return {"symbol": ch, "children": []}, pos + 1

    return _rec(0)


def build_radical_tree(char: str, db: Session) -> dict[str, Any]:
    """Build annotated radical & decomposition tree from HanziCharacter + RadicalComponent rows."""
    target = char.strip()[:1]
    row = db.get(HanziCharacter, target)
    if row is None:
        return {
            "char": target,
            "found": False,
            "decomposition": "？",
            "tree": {"symbol": target, "children": []},
        }

    tree, _ = _parse_ids_tokens(row.decomposition)

    def _annotate(node: dict[str, Any]) -> None:
        sym = node.get("symbol")
        if sym:
            comp_char = db.get(HanziCharacter, sym)
            rad_info = db.get(RadicalComponent, sym)
            node["pinyin"] = comp_char.pinyin if comp_char else (rad_info.pinyin if rad_info else "")
            node["definition"] = comp_char.definition if comp_char else (rad_info.meaning_en if rad_info else "")
            if rad_info:
                node["radical_meaning_en"] = rad_info.meaning_en
                node["radical_meaning_pt"] = rad_info.meaning_pt
        for child in node.get("children", []):
            _annotate(child)

    _annotate(tree)
    radical_row = db.get(RadicalComponent, row.radical) if row.radical else None
    return {
        "char": row.char,
        "found": True,
        "radical": row.radical,
        "radical_meaning_en": radical_row.meaning_en if radical_row else None,
        "radical_meaning_pt": radical_row.meaning_pt if radical_row else None,
        "decomposition": row.decomposition,
        "etymology": json.loads(row.etymology_json or "{}"),
        "tree": tree,
    }
