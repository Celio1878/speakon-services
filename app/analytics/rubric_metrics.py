"""Pure 5-axis skill rubric, 12-week heatmap, and session leaderboard calculations."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.analytics.insights_models import HeatmapDay, SessionScoreSummary, SkillRubric
from app.db.models import ConversationSession, MessageTurn, PronunciationScore

_WORD_RE = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)


def _resolve_tz(tz_name: str) -> ZoneInfo:
    try:
        return ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        return ZoneInfo("UTC")


def _to_local_date_str(dt: datetime, tz: ZoneInfo) -> str:
    aware = dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    return aware.astimezone(tz).date().isoformat()


def compute_vocab_diversity(turns: list[MessageTurn]) -> tuple[int, float]:
    """Return (unique_word_count, normalized root-TTR diversity percentage 0..100)."""
    tokens: list[str] = []
    for t in turns:
        tokens.extend(w.lower() for w in _WORD_RE.findall(t.user_text))
    if not tokens:
        return 0, 0.0
    unique = len(set(tokens))
    root_ttr = unique / math.sqrt(len(tokens))
    score = round(min(100.0, max(0.0, (root_ttr / 7.5) * 100.0)), 1)
    return unique, score


def compute_five_axis_skills(
    turns: list[MessageTurn],
    corr_turn_ids: set[str],
    score_by_turn: dict[str, PronunciationScore],
    *,
    active_days: int,
    window_days: int,
) -> SkillRubric:
    """Compute 0-100 rubric scores across all five coaching dimensions."""
    if not turns:
        return SkillRubric()
    p_vals = [score_by_turn[t.id].overall_score for t in turns if t.id in score_by_turn]
    pron = round(sum(p_vals) / len(p_vals), 1) if p_vals else 70.0
    err_free = round(((len(turns) - sum(1 for t in turns if t.id in corr_turn_ids)) / len(turns)) * 100.0, 1)
    avg_words = sum(len(_WORD_RE.findall(t.user_text)) for t in turns) / len(turns)
    fluency = round(min(100.0, (avg_words / 12.0) * 100.0), 1)
    _, vocab = compute_vocab_diversity(turns)
    target_days = max(1, min(window_days, 21))
    consistency = round(min(100.0, (active_days / target_days) * 100.0), 1)
    return SkillRubric(pronunciation=pron, grammar=err_free, fluency=fluency, vocabulary=vocab, consistency=consistency)


def build_practice_heatmap(turns: list[MessageTurn], *, tz_name: str, days: int = 84) -> list[HeatmapDay]:
    """Build 12-week (84-day) daily practice heatmap with 0..4 intensity levels."""
    tz = _resolve_tz(tz_name)
    today = datetime.now(UTC).astimezone(tz).date()
    counts: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for t in turns:
        key = _to_local_date_str(t.created_at, tz)
        counts[key][0] += 1.0
        counts[key][1] += float(t.duration_sec or 0.0)
    out: list[HeatmapDay] = []
    for offset in range(days - 1, -1, -1):
        day_str = (today - timedelta(days=offset)).isoformat()
        t_cnt, secs = int(counts[day_str][0]), round(counts[day_str][1], 1)
        intensity = 0 if t_cnt == 0 else (1 if t_cnt <= 2 else (2 if t_cnt <= 5 else (3 if t_cnt <= 9 else 4)))
        out.append(HeatmapDay(date=day_str, turns=t_cnt, speaking_seconds=secs, intensity=intensity))
    return out


def build_session_leaderboard(
    sessions: list[ConversationSession],
    turns: list[MessageTurn],
    corr_turn_ids: set[str],
    score_by_turn: dict[str, PronunciationScore],
) -> list[SessionScoreSummary]:
    """Summarize top 12 recent sessions with quality scores for comparison."""
    by_sess: dict[str, list[MessageTurn]] = defaultdict(list)
    for t in turns:
        by_sess[t.session_id].append(t)
    rows: list[SessionScoreSummary] = []
    for sess in sorted(sessions, key=lambda s: s.updated_at, reverse=True):
        st = by_sess.get(sess.id, [])
        if not st:
            continue
        rubric = compute_five_axis_skills(st, corr_turn_ids, score_by_turn, active_days=1, window_days=1)
        avg_w = round(sum(len(_WORD_RE.findall(t.user_text)) for t in st) / len(st), 1)
        q = round(rubric.pronunciation * 0.45 + rubric.grammar * 0.30 + rubric.fluency * 0.25, 1)
        rows.append(
            SessionScoreSummary(
                session_id=sess.id,
                title=sess.title,
                language=sess.target_language,
                cefr_level=sess.cefr_level,
                topic=sess.topic,
                turns=len(st),
                avg_pronunciation=rubric.pronunciation,
                error_free_rate=rubric.grammar,
                avg_words_per_turn=avg_w,
                quality_score=q,
                updated_at=sess.updated_at.isoformat(),
            )
        )
    return rows[:12]
