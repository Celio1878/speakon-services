"""SQLModel relational schema for SpeakOn Desktop Orchestrator."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import Column, ForeignKey, String, UniqueConstraint
from sqlmodel import Field, SQLModel


def utc_now() -> datetime:
    """Return timezone-aware UTC datetime for SQLModel UTCDateTime columns."""
    return datetime.now(UTC)


def new_uuid() -> str:
    """Return a canonical UUID4 string identifier."""
    return str(uuid4())


class User(SQLModel, table=True):
    """Verified SpeakOn learner account."""

    __tablename__ = "users"

    id: str = Field(default_factory=new_uuid, primary_key=True)
    email: str = Field(index=True, unique=True, max_length=320)
    display_name: str | None = Field(default=None, max_length=120)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class AuthIdentity(SQLModel, table=True):
    """Linked passwordless identity (email_otp, apple, google)."""

    __tablename__ = "auth_identities"
    __table_args__ = (UniqueConstraint("provider", "subject", name="uq_auth_provider_subject"),)

    id: str = Field(default_factory=new_uuid, primary_key=True)
    user_id: str = Field(
        sa_column=Column(String, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    )
    provider: str = Field(max_length=32)
    subject: str = Field(max_length=255)
    email: str = Field(max_length=320)
    created_at: datetime = Field(default_factory=utc_now)


class EmailOtpCode(SQLModel, table=True):
    """Single-use salted HMAC-SHA256 email OTP challenge."""

    __tablename__ = "email_otp_codes"

    id: str = Field(default_factory=new_uuid, primary_key=True)
    email: str = Field(index=True, max_length=320)
    salt: str = Field(max_length=64)
    code_hash: str = Field(max_length=128)
    expires_at: datetime
    attempts: int = Field(default=0)
    max_attempts: int = Field(default=5)
    consumed_at: datetime | None = Field(default=None)
    created_at: datetime = Field(default_factory=utc_now)


class AuthSession(SQLModel, table=True):
    """Rotating opaque access & refresh token session with reuse-detection family ID."""

    __tablename__ = "auth_sessions"

    id: str = Field(default_factory=new_uuid, primary_key=True)
    user_id: str = Field(
        sa_column=Column(String, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    )
    family_id: str = Field(default_factory=new_uuid, index=True)
    device_id: str | None = Field(default=None, index=True)
    access_token_hash: str = Field(unique=True, index=True, max_length=128)
    refresh_token_hash: str = Field(unique=True, index=True, max_length=128)
    access_expires_at: datetime
    refresh_expires_at: datetime
    revoked_at: datetime | None = Field(default=None)
    created_at: datetime = Field(default_factory=utc_now)


class PairedDevice(SQLModel, table=True):
    """Mobile device authorized for LAN requests via X-SpeakOn-Device."""

    __tablename__ = "paired_devices"

    id: str = Field(default_factory=new_uuid, primary_key=True)
    user_id: str = Field(
        sa_column=Column(String, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    )
    name: str = Field(default="Mobile Device", max_length=120)
    secret_hash: str = Field(max_length=128)
    last_seen_at: datetime | None = Field(default=None)
    revoked_at: datetime | None = Field(default=None)
    created_at: datetime = Field(default_factory=utc_now)


class PairingCode(SQLModel, table=True):
    """Short-lived single-use QR pairing code generated on loopback."""

    __tablename__ = "pairing_codes"

    id: str = Field(default_factory=new_uuid, primary_key=True)
    user_id: str = Field(
        sa_column=Column(String, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    )
    code_hash: str = Field(unique=True, index=True, max_length=128)
    expires_at: datetime
    consumed_at: datetime | None = Field(default=None)
    created_at: datetime = Field(default_factory=utc_now)


class RoleplayPreset(SQLModel, table=True):
    """Seeded conversation & roleplay scenario catalog."""

    __tablename__ = "roleplay_presets"

    id: str = Field(default_factory=new_uuid, primary_key=True)
    slug: str = Field(unique=True, index=True, max_length=120)
    language: str = Field(index=True, max_length=16)
    tier: int = Field(default=1)
    cefr_level: str = Field(index=True, max_length=8)
    topic: str = Field(index=True, max_length=64)
    title: str = Field(max_length=160)
    description: str = Field(max_length=500)
    system_directive: str = Field(max_length=1000)
    starter_prompt: str = Field(max_length=500)


class ConversationSession(SQLModel, table=True):
    """User voice/text tutoring conversation session."""

    __tablename__ = "conversation_sessions"

    id: str = Field(default_factory=new_uuid, primary_key=True)
    user_id: str = Field(
        sa_column=Column(String, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    )
    target_language: str = Field(default="en", max_length=16)
    native_language: str = Field(default="pt-BR", max_length=16)
    cefr_level: str = Field(default="A2", max_length=8)
    topic: str = Field(default="daily life", max_length=120)
    roleplay_preset_id: str | None = Field(default=None, max_length=64)
    model_name: str | None = Field(default=None, max_length=120)
    title: str = Field(default="Practice Session", max_length=200)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class MessageTurn(SQLModel, table=True):
    """Single user + tutor turn with transcripts, Mandarin fields, audio IDs, and latencies."""

    __tablename__ = "message_turns"

    id: str = Field(default_factory=new_uuid, primary_key=True)
    session_id: str = Field(
        sa_column=Column(String, ForeignKey("conversation_sessions.id", ondelete="CASCADE"), index=True, nullable=False)
    )
    user_id: str = Field(
        sa_column=Column(String, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    )
    turn_index: int = Field(default=0)
    user_text: str
    assistant_reply: str
    translation: str = Field(default="")
    pinyin: str | None = Field(default=None)
    hanzi: str | None = Field(default=None)
    user_audio_id: str | None = Field(default=None, max_length=64)
    assistant_audio_ids_json: str = Field(default="[]")
    pronunciation_feedback_json: str | None = Field(default=None)
    suggested_followups_json: str = Field(default="[]")
    latency_json: str = Field(default="{}")
    duration_sec: float = Field(default=0.0)
    created_at: datetime = Field(default_factory=utc_now, index=True)


class GrammarCorrection(SQLModel, table=True):
    """Inline grammar correction linked to a MessageTurn."""

    __tablename__ = "grammar_corrections"

    id: str = Field(default_factory=new_uuid, primary_key=True)
    turn_id: str = Field(
        sa_column=Column(String, ForeignKey("message_turns.id", ondelete="CASCADE"), index=True, nullable=False)
    )
    original: str
    corrected: str
    explanation: str
    category: str = Field(default="grammar", max_length=64)


class PronunciationScore(SQLModel, table=True):
    """Word-confidence pronunciation proxy score for a MessageTurn."""

    __tablename__ = "pronunciation_scores"

    id: str = Field(default_factory=new_uuid, primary_key=True)
    turn_id: str = Field(
        sa_column=Column(String, ForeignKey("message_turns.id", ondelete="CASCADE"), index=True, nullable=False)
    )
    user_id: str = Field(
        sa_column=Column(String, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    )
    language: str = Field(max_length=16, index=True)
    overall_score: float = Field(default=0.0)
    flagged_words_json: str = Field(default="[]")
    words_json: str = Field(default="[]")
    created_at: datetime = Field(default_factory=utc_now, index=True)


class UserSettings(SQLModel, table=True):
    """Per-user language, script, TTS speed, and timezone preferences."""

    __tablename__ = "user_settings"

    user_id: str = Field(
        sa_column=Column(String, ForeignKey("users.id", ondelete="CASCADE"), primary_key=True, nullable=False)
    )
    native_lang: str = Field(default="pt-BR", max_length=16)
    target_lang: str = Field(default="en", max_length=16)
    pinyin_mode: str = Field(default="full", max_length=24)
    script: str = Field(default="simplified", max_length=24)
    tts_speed: float = Field(default=1.0)
    hands_free: bool = Field(default=False)
    voice_preferences_json: str = Field(default="{}")
    vad_patience: str = Field(default="natural", max_length=16)
    stt_model_size: str = Field(default="small", max_length=16)
    reply_length: str = Field(default="natural", max_length=16)
    audio_retention_days: int = Field(default=0)
    timezone: str = Field(default="UTC", max_length=64)


class DrillItem(SQLModel, table=True):
    """Persisted mastery state for recurring grammar rules and flagged pronunciation words."""

    __tablename__ = "drill_items"
    __table_args__ = (UniqueConstraint("user_id", "kind", "language", "item_key", name="uq_drill_item_user_key"),)

    id: str = Field(default_factory=new_uuid, primary_key=True)
    user_id: str = Field(
        sa_column=Column(String, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    )
    kind: str = Field(max_length=24, index=True)
    language: str = Field(max_length=16, index=True)
    item_key: str = Field(max_length=120, index=True)
    label: str = Field(max_length=160)
    example_original: str | None = Field(default=None)
    example_corrected: str | None = Field(default=None)
    status: str = Field(default="focus", max_length=24, index=True)
    practice_count: int = Field(default=0)
    updated_at: datetime = Field(default_factory=utc_now, index=True)
