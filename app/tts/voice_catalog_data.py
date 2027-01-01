"""Static multi-voice catalog metadata and preview sample phrases."""

from __future__ import annotations

from pydantic import BaseModel


class VoiceOption(BaseModel):
    """Selectable TTS voice metadata."""

    id: str
    label: str
    language: str
    accent: str
    gender: str
    provider: str
    default: bool = False


def _v(
    vid: str, label: str, lang: str, accent: str, gender: str, prov: str = "kokoro", default: bool = False
) -> VoiceOption:
    return VoiceOption(id=vid, label=label, language=lang, accent=accent, gender=gender, provider=prov, default=default)


VOICE_CATALOG: tuple[VoiceOption, ...] = (
    _v("af_heart", "Heart (Warm)", "en", "US", "female", default=True),
    _v("af_bella", "Bella (Expressive)", "en", "US", "female"),
    _v("af_nova", "Nova (Crisp)", "en", "US", "female"),
    _v("am_michael", "Michael (Clear)", "en", "US", "male"),
    _v("am_fenrir", "Fenrir (Deep)", "en", "US", "male"),
    _v("bf_emma", "Emma (Warm)", "en", "UK", "female"),
    _v("bm_george", "George (Classic)", "en", "UK", "male"),
    _v("ef_dora", "Dora (Warm)", "es", "ES", "female", default=True),
    _v("em_alex", "Alex (Clear)", "es", "ES", "male"),
    _v("zf_xiaobei", "Xiaobei (Clear)", "zh", "CN", "female", default=True),
    _v("zf_xiaoni", "Xiaoni (Warm)", "zh", "CN", "female"),
    _v("zm_yunjian", "Yunjian (Studio)", "zh", "CN", "male"),
    _v("zm_yunxi", "Yunxi (Calm)", "zh", "CN", "male"),
    _v("ff_siwis", "Siwis (Classic)", "fr", "FR", "female", default=True),
    _v("if_sara", "Sara (Warm)", "it", "IT", "female", default=True),
    _v("im_nicola", "Nicola (Clear)", "it", "IT", "male"),
    _v("pf_dora", "Dora (Warm)", "pt", "BR", "female", default=True),
    _v("pm_alex", "Alex (Clear)", "pt", "BR", "male"),
    _v("de_DE-thorsten-high", "Thorsten (Studio)", "de", "DE", "male", prov="piper", default=True),
)

VOICE_PREVIEW_SAMPLES: dict[str, str] = {
    "en": "Hi! I am your SpeakOn voice tutor. Ready to practice a natural conversation?",
    "es": "¡Hola! Soy tu tutor de SpeakOn. ¿Listo para practicar una conversación natural?",
    "zh": "你好！我是你的SpeakOn语音老师。我们开始练习自然对话吧！",
    "fr": "Bonjour ! Je suis ton tuteur SpeakOn. Prêt à pratiquer une conversation naturelle ?",
    "it": "Ciao! Sono il tuo tutor SpeakOn. Pronto a fare una conversazione naturale?",
    "pt": "Olá! Eu sou seu tutor do SpeakOn. Vamos praticar uma conversa natural?",
    "de": "Hallo! Ich bin dein SpeakOn-Tutor. Bereit für ein natürliches Gespräch?",
}
