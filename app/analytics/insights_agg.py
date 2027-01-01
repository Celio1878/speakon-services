"""Pure aggregation helpers for coaching quality scores, weaknesses, and telemetry."""

from __future__ import annotations

import json
from collections import Counter, defaultdict

from app.analytics.insights_models import (
    CoachingRecommendation,
    FlaggedWordInsight,
    GrammarCategoryInsight,
    LanguageProgressItem,
)
from app.db.models import ConversationSession, GrammarCorrection, MessageTurn, PronunciationScore


def score_bucket(pron: float, err_free: float, words: float) -> float:
    """Compute composite 0-100 conversation quality score."""
    fluency = min(100.0, (words / 12.0) * 100.0)
    return round(min(100.0, max(0.0, pron * 0.45 + err_free * 0.30 + fluency * 0.25)), 1)


def aggregate_latency(turns: list[MessageTurn]) -> dict[str, float]:
    """Compute mean STT/LLM/TTS/Total latency in milliseconds."""
    sums: dict[str, list[float]] = defaultdict(list)
    for t in turns:
        for key, val in json.loads(t.latency_json or "{}").items():
            if isinstance(val, (int, float)):
                sums[key].append(float(val))
    return {k: round(sum(vs) / len(vs), 1) for k, vs in sums.items() if vs}


def aggregate_grammar(corrections: list[GrammarCorrection]) -> list[GrammarCategoryInsight]:
    """Rank top recurring grammar correction categories with latest example."""
    counts: Counter[str] = Counter(c.category for c in corrections)
    latest = {c.category: c for c in corrections}
    return [
        GrammarCategoryInsight(
            category=cat,
            count=cnt,
            latest_original=latest[cat].original,
            latest_corrected=latest[cat].corrected,
            latest_explanation=latest[cat].explanation,
        )
        for cat, cnt in counts.most_common(6)
    ]


def aggregate_flagged_words(scores: list[PronunciationScore]) -> list[FlaggedWordInsight]:
    """Rank top low-confidence words across scored turns."""
    acc: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in scores:
        for w in json.loads(row.words_json or "[]"):
            if isinstance(w, dict) and w.get("flagged") and str(w.get("text", "")).strip():
                acc[(str(w["text"]).strip().lower(), row.language)].append(float(w.get("probability", 0.5)) * 100.0)
    ranked = sorted(acc.items(), key=lambda x: (-len(x[1]), x[0][0]))[:10]
    return [
        FlaggedWordInsight(word=w, language=lg, count=len(cs), avg_confidence=round(sum(cs) / len(cs), 1))
        for (w, lg), cs in ranked
    ]


def aggregate_languages(
    turns: list[MessageTurn],
    session_map: dict[str, ConversationSession],
    score_by_turn: dict[str, PronunciationScore],
) -> list[LanguageProgressItem]:
    """Summarize practice depth and pronunciation average per target language."""
    groups: dict[str, list[MessageTurn]] = defaultdict(list)
    for t in turns:
        groups[session_map[t.session_id].target_language].append(t)
    items: list[LanguageProgressItem] = []
    for lg, ts in sorted(groups.items()):
        p_vals = [score_by_turn[t.id].overall_score for t in ts if t.id in score_by_turn]
        avg_p = round(sum(p_vals) / len(p_vals), 1) if p_vals else 0.0
        avg_w = round(sum(len(t.user_text.split()) for t in ts) / len(ts), 1)
        items.append(
            LanguageProgressItem(
                language=lg,
                sessions=len({t.session_id for t in ts}),
                turns=len(ts),
                speaking_seconds=round(sum(t.duration_sec or 0.0 for t in ts), 1),
                avg_pronunciation=avg_p,
                avg_words_per_turn=avg_w,
                latest_cefr=session_map[ts[-1].session_id].cefr_level,
            )
        )
    return items


def build_recommendations(
    language: str | None,
    lang_items: list[LanguageProgressItem],
    gram_items: list[GrammarCategoryInsight],
    flagged: list[FlaggedWordInsight],
    avg_words: float,
    mastered_keys: set[tuple[str, str]] | None = None,
) -> list[CoachingRecommendation]:
    """Generate prioritized actionable recommendations excluding mastered drill items."""
    recs: list[CoachingRecommendation] = []
    skip = mastered_keys or set()
    fallback_lang = language or (lang_items[0].language if lang_items else "en")
    gram_pick = next((g for g in gram_items if ("grammar", g.category.lower()) not in skip), None)
    if gram_pick:
        recs.append(
            CoachingRecommendation(
                kind="grammar",
                priority=1,
                title_key="focusGrammar",
                target_language=fallback_lang,
                focus_value=gram_pick.category,
                practice_topic="daily-life",
                practice_sentence=gram_pick.latest_corrected,
            )
        )
    pron_pick = next((f for f in flagged if ("pronunciation", f.word.lower()) not in skip), None)
    if pron_pick:
        recs.append(
            CoachingRecommendation(
                kind="pronunciation",
                priority=2,
                title_key="focusPronunciation",
                target_language=pron_pick.language,
                focus_value=pron_pick.word,
                practice_topic="small-talk",
                practice_sentence=pron_pick.word,
            )
        )
    if avg_words < 8.0:
        recs.append(
            CoachingRecommendation(
                kind="fluency",
                priority=3,
                title_key="buildFluency",
                target_language=fallback_lang,
                focus_value=f"{avg_words}",
                practice_topic="job-tech-interview",
            )
        )
    return recs
