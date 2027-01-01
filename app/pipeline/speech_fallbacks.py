"""Localized safe fallback replies and short-clip Whisper hallucination constants."""

from __future__ import annotations

SHORT_HALLUCINATIONS: frozenset[str] = frozenset(
    {
        "thank you",
        "thanks for watching",
        "thank you for watching",
        "thanks",
        "you",
        "bye",
        "mbc 뉴스",
        "subtitles by",
        "amara org",
        "谢谢观看",
        "请不吝点赞",
    }
)

SAFE_FALLBACKS: dict[str, tuple[str, ...]] = {
    "en": (
        "Go ahead, I'm listening—what happened next?",
        "That's a great angle. Tell me a bit more.",
        "Fair enough! How do you usually handle that?",
        "Got it. What else stood out to you?",
    ),
    "es": (
        "Sigue adelante, te escucho. ¿Qué pasó después?",
        "Buen punto. Cuéntame un poco más sobre eso.",
        "Tiene sentido. ¿Qué fue lo que más te gustó?",
        "Claro, te entiendo. ¿Cómo sueles manejarlo?",
    ),
    "zh": (
        "挺有意思的，后来怎么样了？",
        "我明白了，你平时也经常这样做吗？",
        "听起来不错！最特别的地方是什么？",
        "有道理，可以再多说说细节吗？",
    ),
    "pt": (
        "Pode continuar, estou ouvindo. O que aconteceu depois?",
        "Faz sentido! Como você costuma lidar com isso?",
        "Boa observação. O que mais chamou atenção?",
        "Entendi. Me conta mais um detalhe disso.",
    ),
    "de": (
        "Erzähl ruhig weiter. Wie ging es dann weiter?",
        "Spannend! Wie gehst du normalerweise damit um?",
        "Das klingt nachvollziehbar. Was hat dir gefallen?",
        "Alles klar. Magst du noch ein Detail teilen?",
    ),
    "it": (
        "Vai pure avanti, ti ascolto. Cos'è successo dopo?",
        "Interessante! Come ti trovi di solito?",
        "Ha senso. Qual è la parte che ti è piaciuta di più?",
        "Capisco. Raccontami ancora un dettaglio.",
    ),
    "fr": (
        "Continue, je t'écoute. Qu'est-ce qui s'est passé ensuite ?",
        "C'est un bon point. Comment tu gères ça d'habitude ?",
        "Je vois ! Qu'est-ce qui t'a le plus marqué ?",
        "D'accord, raconte-moi un peu plus de détails.",
    ),
}
