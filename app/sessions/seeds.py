"""Deterministic idempotent seeder for Tier 1 (EN/ES/ZH) and Tier 2 (PT/DE/IT/FR) roleplays."""

from __future__ import annotations

from sqlmodel import Session, select

from app.db.models import RoleplayPreset

_TIER1_TOPICS: list[tuple[str, str, str, str]] = [
    ("daily-life", "A2", "Morning Routine & Errands", "Practice everyday plans, errands, and casual schedules."),
    ("travel", "A2", "Airport Check-In & Hotel", "Navigate check-in desks, directions, and travel requests."),
    ("ordering-food", "A1", "Ordering at a Local Cafe", "Order drinks, customize meals, and ask about ingredients."),
    ("small-talk", "B1", "Meeting New Colleagues", "Keep friendly small talk flowing with follow-up questions."),
    (
        "job-tech-interview",
        "B2",
        "Engineering & Product Interview",
        "Explain architecture tradeoffs and past projects clearly.",
    ),
    ("business", "B2", "Client Status Sync", "Align on milestones, blockers, and next steps professionally."),
]

_LANG_STARTERS: dict[str, dict[str, str]] = {
    "en": {
        "daily-life": "What does your typical morning look like?",
        "travel": "Good afternoon! Do you have your passport ready for check-in?",
        "ordering-food": "Welcome in! What can I get started for you today?",
        "small-talk": "Hi! Great to meet you—how has your week been going?",
        "job-tech-interview": "Tell me about a system you built and a tough tradeoff you made.",
        "business": "Thanks for joining. What are the top priorities for this sprint?",
    },
    "es": {
        "daily-life": "¡Hola! ¿Cómo es tu rutina normal por la mañana?",
        "travel": "¡Buenas tardes! ¿Tiene su pasaporte para el registro?",
        "ordering-food": "¡Bienvenido! ¿Qué le gustaría pedir hoy?",
        "small-talk": "¡Hola! Mucho gusto. ¿Cómo ha estado tu semana?",
        "job-tech-interview": "Cuéntame sobre un proyecto técnico reciente y los retos que resolviste.",
        "business": "Gracias por conectarte. ¿Cuáles son las prioridades de esta semana?",
    },
    "zh": {
        "daily-life": "你好！你每天早上通常几点起床，做什么？",
        "travel": "你好！请出示你的护照，你想办理入住吗？",
        "ordering-food": "欢迎光临！请问今天想喝点什么？",
        "small-talk": "你好！很高兴认识你，你最近怎么样？",
        "job-tech-interview": "请介绍一下你最近做过的一个技术项目。",
        "business": "谢谢参加今天的会议，这周最重要的任务是什么？",
    },
}

_TIER2_STARTERS: list[tuple[str, str, str, str, str]] = [
    ("pt", "A2", "daily-life", "Café e Rotina Diária", "Olá! Como está sendo o seu dia hoje?"),
    ("de", "A2", "ordering-food", "Im Café bestellen", "Guten Tag! Was möchten Sie heute bestellen?"),
    ("it", "A2", "travel", "In giro per la città", "Buongiorno! Dove desidera andare oggi?"),
    ("fr", "A2", "small-talk", "Conversation quotidienne", "Bonjour ! Comment s'est passée votre journée ?"),
]


def build_seed_presets() -> list[RoleplayPreset]:
    """Build deterministic Tier 1 and Tier 2 roleplay presets."""
    presets: list[RoleplayPreset] = []
    for lang, starters in _LANG_STARTERS.items():
        for topic, cefr, title, desc in _TIER1_TOPICS:
            presets.append(
                RoleplayPreset(
                    slug=f"{lang}-{topic}",
                    language=lang,
                    tier=1,
                    cefr_level=cefr,
                    topic=topic,
                    title=title,
                    description=desc,
                    system_directive=f"Play the counterpart in '{title}' ({topic}). {desc}",
                    starter_prompt=starters[topic],
                )
            )
    for lang, cefr, topic, title, starter in _TIER2_STARTERS:
        presets.append(
            RoleplayPreset(
                slug=f"{lang}-{topic}",
                language=lang,
                tier=2,
                cefr_level=cefr,
                topic=topic,
                title=title,
                description=f"Standard guided conversation practice in {lang.upper()}.",
                system_directive=f"Guide a friendly {cefr} conversation around {title}.",
                starter_prompt=starter,
            )
        )
    return presets


def seed_roleplays(db: Session) -> int:
    """Insert missing roleplay presets idempotently and return count inserted."""
    existing_slugs = set(db.exec(select(RoleplayPreset.slug)).all())
    inserted = 0
    for preset in build_seed_presets():
        if preset.slug not in existing_slugs:
            db.add(preset)
            inserted += 1
    if inserted:
        db.commit()
    return inserted
