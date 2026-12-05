"""Geometric stroke resampling, normalization, DTW freehand matching, and order validation."""

from __future__ import annotations

import json
import math
from typing import Any

from sqlmodel import Session, col, select

from app.mandarin.models import HanziCharacter

Point = tuple[float, float]
Stroke = list[Point]


def resample_stroke(points: Stroke, n: int = 16) -> Stroke:
    """Resample a polyline onto `n` equidistant points along arc length."""
    if not points:
        return []
    if len(points) == 1:
        return [points[0] for _ in range(n)]

    deduped: Stroke = [points[0]]
    for pt in points[1:]:
        if math.hypot(pt[0] - deduped[-1][0], pt[1] - deduped[-1][1]) > 1e-6:
            deduped.append(pt)
    if len(deduped) == 1:
        return [deduped[0] for _ in range(n)]

    cum_lengths: list[float] = [0.0]
    for idx in range(1, len(deduped)):
        seg = math.hypot(deduped[idx][0] - deduped[idx - 1][0], deduped[idx][1] - deduped[idx - 1][1])
        cum_lengths.append(cum_lengths[-1] + seg)

    total_len = cum_lengths[-1]
    if total_len <= 1e-6:
        return [deduped[0] for _ in range(n)]

    result: Stroke = []
    seg_idx = 0
    for step in range(n):
        target = (total_len * step) / max(1, n - 1)
        while seg_idx < len(cum_lengths) - 2 and cum_lengths[seg_idx + 1] < target:
            seg_idx += 1
        d0 = cum_lengths[seg_idx]
        d1 = cum_lengths[seg_idx + 1]
        ratio = 0.0 if d1 - d0 <= 1e-9 else (target - d0) / (d1 - d0)
        p0 = deduped[seg_idx]
        p1 = deduped[seg_idx + 1]
        result.append((round(p0[0] + ratio * (p1[0] - p0[0]), 4), round(p0[1] + ratio * (p1[1] - p0[1]), 4)))
    return result


def normalize_strokes(strokes: list[Stroke], *, flip_y_from_font_space: bool = False) -> list[Stroke]:
    """Normalize strokes into `[0, 1] x [0, 1]` top-down coordinates preserving aspect ratio."""
    transformed: list[Stroke] = []
    xs: list[float] = []
    ys: list[float] = []
    for stroke in strokes:
        pts: Stroke = []
        for x, y in stroke:
            yy = (900.0 - float(y)) if flip_y_from_font_space else float(y)
            xx = float(x)
            pts.append((xx, yy))
            xs.append(xx)
            ys.append(yy)
        if pts:
            transformed.append(pts)

    if not xs or not ys:
        return []

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span = max(max_x - min_x, max_y - min_y, 1.0)
    pad_x = (span - (max_x - min_x)) / 2.0
    pad_y = (span - (max_y - min_y)) / 2.0

    normalized: list[Stroke] = []
    for pts in transformed:
        normalized.append(
            [
                (
                    round((px - min_x + pad_x) / span, 4),
                    round((py - min_y + pad_y) / span, 4),
                )
                for px, py in pts
            ]
        )
    return normalized


def prepare_reference_medians(raw_medians: list[list[list[float | int]]], n_points: int = 16) -> list[Stroke]:
    """Convert Make Me a Hanzi font-space medians into top-down `[0, 1]` resampled strokes."""
    converted: list[Stroke] = [
        [(float(pt[0]), float(pt[1])) for pt in stroke if len(pt) >= 2] for stroke in raw_medians if stroke
    ]
    norm = normalize_strokes(converted, flip_y_from_font_space=True)
    return [resample_stroke(stroke, n=n_points) for stroke in norm if stroke]


def dtw_distance(a: Stroke, b: Stroke) -> float:
    """Compute length-normalized Dynamic Time Warping distance between two 2D polylines."""
    if not a or not b:
        return float("inf")
    m, n = len(a), len(b)
    dp = [[float("inf")] * (n + 1) for _ in range(m + 1)]
    dp[0][0] = 0.0
    for i in range(1, m + 1):
        ax, ay = a[i - 1]
        for j in range(1, n + 1):
            bx, by = b[j - 1]
            cost = math.hypot(ax - bx, ay - by)
            dp[i][j] = cost + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[m][n] / max(m, n)


def _direction_cosine(a: Stroke, b: Stroke) -> float:
    if len(a) < 2 or len(b) < 2:
        return 1.0
    vax, vay = a[-1][0] - a[0][0], a[-1][1] - a[0][1]
    vbx, vby = b[-1][0] - b[0][0], b[-1][1] - b[0][1]
    ma = math.hypot(vax, vay)
    mb = math.hypot(vbx, vby)
    if ma < 1e-4 or mb < 1e-4:
        return 0.5
    return (vax * vbx + vay * vby) / (ma * mb)


def validate_stroke_order(
    drawn_stroke: Stroke,
    target_median: Stroke,
    *,
    max_dtw: float = 0.36,
    min_dir_cosine: float = 0.25,
) -> dict[str, Any]:
    """Validate whether a user-drawn stroke matches a target reference stroke in shape & direction."""
    if len(drawn_stroke) < 2 or not target_median:
        return {"matched": False, "distance": 1.0, "direction_cosine": 0.0, "reason": "stroke_too_short"}

    drawn_res = resample_stroke(drawn_stroke, n=len(target_median))
    dist = dtw_distance(drawn_res, target_median)
    cos_sim = _direction_cosine(drawn_res, target_median)
    matched = dist <= max_dtw and cos_sim >= min_dir_cosine
    reason = "ok" if matched else ("wrong_direction" if cos_sim < min_dir_cosine else "off_path")
    return {
        "matched": matched,
        "distance": round(dist, 4),
        "direction_cosine": round(cos_sim, 4),
        "reason": reason,
    }


def match_freehand_strokes(
    drawn_strokes: list[Stroke],
    candidates: list[dict[str, Any]],
    *,
    top_k: int = 10,
    stroke_tolerance: int = 1,
) -> list[dict[str, Any]]:
    """Rank candidate characters against drawn strokes using stroke count window + DTW + direction."""
    if not drawn_strokes:
        return []

    norm_drawn = [resample_stroke(s, n=16) for s in normalize_strokes(drawn_strokes, flip_y_from_font_space=False) if s]
    if not norm_drawn:
        return []
    drawn_count = len(norm_drawn)

    scored: list[dict[str, Any]] = []
    for cand in candidates:
        cand_strokes: list[Stroke] = cand.get("medians", [])
        if not cand_strokes:
            continue
        cand_count = len(cand_strokes)
        if abs(cand_count - drawn_count) > stroke_tolerance:
            continue

        pair_count = min(cand_count, drawn_count)
        stroke_costs: list[float] = []
        for idx in range(pair_count):
            dtw = dtw_distance(norm_drawn[idx], cand_strokes[idx])
            dir_cos = _direction_cosine(norm_drawn[idx], cand_strokes[idx])
            dir_penalty = max(0.0, 1.0 - dir_cos) * 0.25
            stroke_costs.append(dtw + dir_penalty)

        # Normalize difference in total stroke count lightly inside tolerance window.
        count_penalty = abs(cand_count - drawn_count) * 0.12
        score = (sum(stroke_costs) / max(1, pair_count)) + count_penalty
        scored.append(
            {
                "char": cand["char"],
                "pinyin": cand.get("pinyin", ""),
                "definition": cand.get("definition", ""),
                "stroke_count": cand_count,
                "hsk_level": cand.get("hsk_level"),
                "score": round(score, 4),
            }
        )

    scored.sort(key=lambda item: (float(item["score"]), abs(int(item["stroke_count"]) - drawn_count)))
    return scored[:top_k]


def build_stroke_matcher_index(db: Session, *, max_hsk_level: int | None = None) -> list[dict[str, Any]]:
    """Load compact stroke-matcher index rows from HanziCharacter table."""
    stmt = select(HanziCharacter).where(HanziCharacter.stroke_count > 0)
    if max_hsk_level is not None:
        stmt = stmt.where(
            HanziCharacter.hsk_level.is_not(None),  # type: ignore[union-attr]
            HanziCharacter.hsk_level <= max_hsk_level,  # type: ignore[operator]
        )
    rows = db.exec(stmt.order_by(col(HanziCharacter.stroke_count), col(HanziCharacter.char))).all()

    index: list[dict[str, Any]] = []
    for row in rows:
        try:
            raw_medians = json.loads(row.resampled_medians_json)
        except json.JSONDecodeError:
            raw_medians = []
        if not raw_medians:
            continue
        medians: list[Stroke] = [[(float(pt[0]), float(pt[1])) for pt in s] for s in raw_medians if s]
        if not medians:
            continue
        index.append(
            {
                "char": row.char,
                "pinyin": row.pinyin,
                "definition": row.definition,
                "stroke_count": row.stroke_count,
                "hsk_level": row.hsk_level,
                "medians": medians,
            }
        )
    return index
