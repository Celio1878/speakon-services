"""CPU-only unit and Hypothesis property tests for Mandarin linguistics & stroke matching."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sqlmodel import Session

from app.core.db import create_db_engine, init_db
from app.mandarin.linguistics import (
    analyze_text_linguistics,
    apply_tone_sandhi,
    build_radical_tree,
    convert_script,
    segment_chinese,
    to_marked_pinyin,
    to_numeric_pinyin,
)
from app.mandarin.models import HanziCharacter
from app.mandarin.seeder import seed_mandarin_curriculum
from app.mandarin.strokes import (
    dtw_distance,
    match_freehand_strokes,
    prepare_reference_medians,
    validate_stroke_order,
)
from tests.conftest import build_test_settings

# Fixed-sentence golden table verifying deterministic segmentation + tone-marked/numeric Pinyin.
GOLDEN_SENTENCES: list[tuple[str, list[str], str, str]] = [
    ("你好吗", ["你好", "吗"], "nǐ hǎo ma", "ni3 hao3 ma"),
    ("我在家喝茶", ["我", "在家", "喝茶"], "wǒ zài jiā hē chá", "wo3 zai4 jia1 he1 cha2"),
    ("我买三本书", ["我", "买", "三", "本书"], "wǒ mǎi sān běn shū", "wo3 mai3 san1 ben3 shu1"),
    ("绿茶很好喝", ["绿茶", "很", "好喝"], "lǜ chá hěn hǎo hē", "lv4 cha2 hen3 hao3 he1"),
]


@pytest.mark.parametrize("text,expected_segments,expected_marked,expected_numeric", GOLDEN_SENTENCES)
def test_fixed_sentence_golden_table(
    text: str,
    expected_segments: list[str],
    expected_marked: str,
    expected_numeric: str,
) -> None:
    """Verify deterministic jieba segmentation and pypinyin tone output on fixed golden rows."""
    segs = segment_chinese(text)
    assert all(tok in text for tok in segs)
    assert "".join(segs) == text
    assert segs == expected_segments
    assert to_marked_pinyin(text) == expected_marked
    assert to_numeric_pinyin(text) == expected_numeric


def test_sandhi_rules_cover_third_tone_bu_and_yi() -> None:
    """Verify 3+3->2+3, 不+4->2, 一+4->2, 一+1/2/3->4, and ordinal 第一 invariance."""
    nihao = apply_tone_sandhi("你好")
    assert [(x["char"], x["base_tone"], x["spoken_tone"], x["sandhi_rule"]) for x in nihao] == [
        ("你", 3, 2, "third_tone_sandhi"),
        ("好", 3, 3, None),
    ]

    bushi = apply_tone_sandhi("不是")
    assert [(x["char"], x["base_tone"], x["spoken_tone"], x["sandhi_rule"]) for x in bushi] == [
        ("不", 4, 2, "bu_tone4_to_2"),
        ("是", 4, 4, None),
    ]

    yige = apply_tone_sandhi("一个")
    assert yige[0]["spoken_tone"] == 2
    assert yige[0]["sandhi_rule"] == "yi_tone4_to_2"

    yitian = apply_tone_sandhi("一天")
    assert yitian[0]["spoken_tone"] == 4
    assert yitian[0]["sandhi_rule"] == "yi_tone123_to_4"

    diyi = apply_tone_sandhi("第一")
    assert diyi[1]["spoken_tone"] == 1
    assert diyi[1]["sandhi_rule"] is None


_CONCORDANT_SAMPLE_CHARS = list("今天我在家里看书喝热茶说汉语北京学写字好朋友")


@given(chars=st.lists(st.sampled_from(_CONCORDANT_SAMPLE_CHARS), min_size=1, max_size=12))
@settings(max_examples=40, deadline=None)
def test_opencc_roundtrip_property(chars: list[str]) -> None:
    """Simplified -> Traditional -> Simplified preserves unambiguous sample strings cleanly."""
    simp = "".join(chars)
    trad = convert_script(simp, "s2t")
    back = convert_script(trad, "t2s")
    assert back == simp


def test_stroke_resampling_matching_and_order_validation() -> None:
    """Verify 16-pt resampling, font Y-flip, freehand DTW candidate ranking, and stroke direction validation."""
    horizontal_font = [[100, 500], [800, 500]]
    vertical_font = [[450, 800], [450, 100]]
    ren_left_font = [[500, 800], [380, 450], [200, 150]]
    ren_right_font = [[420, 550], [650, 320], [820, 150]]

    shi_medians = prepare_reference_medians([horizontal_font, vertical_font], n_points=16)
    ren_medians = prepare_reference_medians([ren_left_font, ren_right_font], n_points=16)
    assert len(shi_medians[0]) == 16
    assert shi_medians[1][0][1] < shi_medians[1][-1][1]

    candidates = [
        {
            "char": "十",
            "pinyin": "shí",
            "definition": "ten",
            "stroke_count": 2,
            "hsk_level": 1,
            "medians": shi_medians,
        },
        {
            "char": "人",
            "pinyin": "rén",
            "definition": "person",
            "stroke_count": 2,
            "hsk_level": 1,
            "medians": ren_medians,
        },
    ]

    # Top-down canvas draw matching 十 (horizontal then downward vertical).
    drawn_shi = [
        [(20.0, 150.0), (160.0, 150.0)],
        [(90.0, 20.0), (90.0, 280.0)],
    ]
    ranked = match_freehand_strokes(drawn_shi, candidates, top_k=5)
    assert ranked[0]["char"] == "十"
    assert dtw_distance(shi_medians[0], shi_medians[0]) == 0.0

    # Valid direction vs reversed direction check on first stroke of 十.
    ok_res = validate_stroke_order([(0.1, 0.5), (0.9, 0.5)], shi_medians[0])
    bad_dir_res = validate_stroke_order([(0.9, 0.5), (0.1, 0.5)], shi_medians[0])
    assert ok_res["matched"] is True
    assert bad_dir_res["matched"] is False
    assert bad_dir_res["reason"] == "wrong_direction"


def test_radical_tree_and_analyze_helper(tmp_path) -> None:
    """Verify IDS decomposition tree and analyze_text_linguistics aggregate output."""
    engine = create_db_engine(build_test_settings(tmp_path))
    init_db(engine)
    with Session(engine) as db:
        seed_mandarin_curriculum(db)
        db.add(
            HanziCharacter(
                char="好",
                traditional="好",
                pinyin="hǎo",
                pinyin_numeric="hao3",
                definition="good",
                radical="女",
                stroke_count=6,
                hsk_level=1,
                decomposition="⿰女子",
                etymology_json='{"type":"ideographic","hint":"woman and child"}',
            )
        )
        db.commit()
        tree = build_radical_tree("好", db)
        assert tree["found"] is True
        assert tree["radical"] == "女"
        assert tree["tree"]["operator"] == "⿰"
        assert [c["symbol"] for c in tree["tree"]["children"]] == ["女", "子"]

    analysis = analyze_text_linguistics("你好！")
    assert analysis["traditional"] == "你好！"
    assert analysis["spoken_pinyin"].startswith("ní hǎo")
