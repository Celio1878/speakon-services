"""Passwordless authentication, profile, and settings HTTP routes."""

from __future__ import annotations

import json
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from sqlmodel import Session

from app.auth.deps import get_current_user, get_db
from app.auth.mailer import Mailer
from app.auth.oauth import OAuthVerifierProtocol
from app.auth.service import (
    ACCESS_TTL_SECONDS,
    delete_user_and_media,
    login_with_oauth,
    normalize_email,
    revoke_access_session,
    rotate_refresh_session,
    start_email_otp,
    verify_email_otp,
)
from app.core.config import Settings, get_settings
from app.db.models import User, UserSettings

router = APIRouter(tags=["auth"])
_bearer_scheme = HTTPBearer(auto_error=False)


class AuthProvidersResponse(BaseModel):
    """Currently active passwordless login methods."""

    email_otp: bool = True
    apple: bool
    google: bool


class EmailOtpStartRequest(BaseModel):
    """Request to start passwordless Email OTP login."""

    email: str = Field(min_length=3, max_length=320)


class EmailOtpStartResponse(BaseModel):
    """Uniform 202 response preventing email enumeration."""

    accepted: bool = True
    expires_in_sec: int = 600


class EmailOtpVerifyRequest(BaseModel):
    """Verify 6-digit email OTP code."""

    email: str = Field(min_length=3, max_length=320)
    code: str = Field(min_length=6, max_length=6, pattern=r"^\d{6}$")


class AppleAuthRequest(BaseModel):
    """Verify Sign in with Apple OIDC identity token."""

    id_token: str = Field(min_length=10)
    nonce: str | None = None
    display_name: str | None = Field(default=None, max_length=120)


class GoogleAuthRequest(BaseModel):
    """Verify Sign in with Google OAuth ID token."""

    id_token: str = Field(min_length=10)


class RefreshRequest(BaseModel):
    """Rotate refresh token for a new access + refresh token pair."""

    refresh_token: str = Field(min_length=10)


class UserProfile(BaseModel):
    """Authenticated user profile."""

    id: str
    email: str
    display_name: str | None


class TokenResponse(BaseModel):
    """Opaque rotating session token response."""

    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int = ACCESS_TTL_SECONDS
    user: UserProfile


class UserSettingsResponse(BaseModel):
    """User preferences payload."""

    native_lang: str
    target_lang: str
    pinyin_mode: str
    script: str
    tts_speed: float
    hands_free: bool
    voice_preferences: dict[str, str] = Field(default_factory=dict)
    vad_patience: Literal["quick", "natural", "patient"] = "natural"
    stt_model_size: Literal["small", "medium"] = "small"
    reply_length: Literal["short", "natural", "detailed"] = "natural"
    audio_retention_days: Literal[0, 30, 90] = 0
    timezone: str


class UserSettingsUpdate(BaseModel):
    """Partial update to user settings."""

    native_lang: str | None = Field(default=None, max_length=16)
    target_lang: str | None = Field(default=None, max_length=16)
    pinyin_mode: str | None = Field(default=None, pattern=r"^(full|hover|hanzi|hanzi_only|pinyin)$")
    script: str | None = Field(default=None, pattern=r"^(simplified|traditional)$")
    tts_speed: float | None = Field(default=None, ge=0.5, le=2.0)
    hands_free: bool | None = None
    voice_preferences: dict[str, str] | None = None
    vad_patience: Literal["quick", "natural", "patient"] | None = None
    stt_model_size: Literal["small", "medium"] | None = None
    reply_length: Literal["short", "natural", "detailed"] | None = None
    audio_retention_days: Literal[0, 30, 90] | None = None
    timezone: str | None = Field(default=None, max_length=64)


def _serialize_user_settings(row: UserSettings) -> UserSettingsResponse:
    raw_prefs = json.loads(row.voice_preferences_json or "{}")
    prefs = raw_prefs if isinstance(raw_prefs, dict) else {}
    patience = row.vad_patience if row.vad_patience in ("quick", "natural", "patient") else "natural"
    stt_size = row.stt_model_size if row.stt_model_size in ("small", "medium") else "small"
    reply_len = row.reply_length if row.reply_length in ("short", "natural", "detailed") else "natural"
    retention = row.audio_retention_days if row.audio_retention_days in (0, 30, 90) else 0
    return UserSettingsResponse(
        native_lang=row.native_lang,
        target_lang=row.target_lang,
        pinyin_mode=row.pinyin_mode,
        script=row.script,
        tts_speed=row.tts_speed,
        hands_free=row.hands_free,
        voice_preferences={str(k): str(v) for k, v in prefs.items()},
        vad_patience=patience,  # type: ignore[arg-type]
        stt_model_size=stt_size,  # type: ignore[arg-type]
        reply_length=reply_len,  # type: ignore[arg-type]
        audio_retention_days=retention,  # type: ignore[arg-type]
        timezone=row.timezone,
    )


class MeResponse(BaseModel):
    """Current user profile + settings."""

    user: UserProfile
    settings: UserSettingsResponse


def get_mailer(request: Request) -> Mailer:
    """Resolve active Mailer from app state."""
    mailer: Mailer = request.app.state.mailer
    return mailer


def get_oauth_verifier(request: Request) -> OAuthVerifierProtocol:
    """Resolve active OAuthVerifier from app state."""
    verifier: OAuthVerifierProtocol = request.app.state.oauth_verifier
    return verifier


def _to_user_profile(user: User) -> UserProfile:
    return UserProfile(id=user.id, email=user.email, display_name=user.display_name)


@router.get("/api/auth/providers", response_model=AuthProvidersResponse)
async def list_auth_providers(settings: Settings = Depends(get_settings)) -> AuthProvidersResponse:
    """Return active passwordless login methods auto-enabled from .env."""
    return AuthProvidersResponse(
        email_otp=True,
        apple=bool(settings.apple_client_id),
        google=bool(settings.google_client_ids),
    )


@router.post("/api/auth/email/start", response_model=EmailOtpStartResponse, status_code=status.HTTP_202_ACCEPTED)
async def email_otp_start(
    payload: EmailOtpStartRequest,
    request: Request,
    db: Session = Depends(get_db),
    mailer: Mailer = Depends(get_mailer),
    settings: Settings = Depends(get_settings),
) -> EmailOtpStartResponse:
    """Issue and email a 6-digit passwordless OTP code (rate limited per IP and per email)."""
    email_norm = normalize_email(payload.email)
    if "@" not in email_norm:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Invalid email address")

    if settings.rate_limit_enabled:
        client_host = request.client.host if request.client else "unknown"
        rl = request.app.state.rate_limiter
        rl.check(f"otp_ip:{client_host}", limit=20, window_sec=3600.0)
        rl.check(f"otp_email:{email_norm}", limit=5, window_sec=3600.0)

    await start_email_otp(db, mailer, settings, email=email_norm)
    return EmailOtpStartResponse()


@router.post("/api/auth/email/verify", response_model=TokenResponse)
async def email_otp_verify(
    payload: EmailOtpVerifyRequest,
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TokenResponse:
    """Verify 6-digit OTP code and issue rotating access & refresh tokens."""
    device_id = getattr(request.state, "paired_device_id", None)
    user, access_token, refresh_token = verify_email_otp(
        db,
        settings,
        email=payload.email,
        code=payload.code,
        device_id=device_id,
    )
    return TokenResponse(access_token=access_token, refresh_token=refresh_token, user=_to_user_profile(user))


@router.post("/api/auth/apple", response_model=TokenResponse)
async def apple_login(
    payload: AppleAuthRequest,
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    verifier: OAuthVerifierProtocol = Depends(get_oauth_verifier),
) -> TokenResponse:
    """Sign in with Apple using OIDC ID token verification (auto-enabled by .env)."""
    if not settings.apple_client_id:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Apple Sign-In not configured")
    try:
        claims = await verifier.verify_apple(payload.id_token, nonce=payload.nonce)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=f"Invalid Apple token: {exc}") from exc

    if payload.display_name and not claims.display_name:
        claims = type(claims)(
            provider=claims.provider,
            subject=claims.subject,
            email=claims.email,
            display_name=payload.display_name.strip(),
        )
    device_id = getattr(request.state, "paired_device_id", None)
    user, access_token, refresh_token = login_with_oauth(db, claims, device_id=device_id)
    return TokenResponse(access_token=access_token, refresh_token=refresh_token, user=_to_user_profile(user))


@router.post("/api/auth/google", response_model=TokenResponse)
async def google_login(
    payload: GoogleAuthRequest,
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    verifier: OAuthVerifierProtocol = Depends(get_oauth_verifier),
) -> TokenResponse:
    """Sign in with Google using OAuth 2.0 ID token verification (auto-enabled by .env)."""
    if not settings.google_client_ids:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Google Sign-In not configured")
    try:
        claims = await verifier.verify_google(payload.id_token)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=f"Invalid Google token: {exc}") from exc

    device_id = getattr(request.state, "paired_device_id", None)
    user, access_token, refresh_token = login_with_oauth(db, claims, device_id=device_id)
    return TokenResponse(access_token=access_token, refresh_token=refresh_token, user=_to_user_profile(user))


@router.post("/api/auth/refresh", response_model=TokenResponse)
async def refresh_session_route(payload: RefreshRequest, db: Session = Depends(get_db)) -> TokenResponse:
    """Rotate refresh token; revokes token family on reuse."""
    user, access_token, refresh_token = rotate_refresh_session(db, refresh_token=payload.refresh_token)
    return TokenResponse(access_token=access_token, refresh_token=refresh_token, user=_to_user_profile(user))


@router.post("/api/auth/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
) -> None:
    """Revoke current access session."""
    if credentials is not None:
        revoke_access_session(db, access_token=credentials.credentials)


@router.get("/api/me", response_model=MeResponse)
async def get_me(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> MeResponse:
    """Return authenticated user profile and preferences."""
    settings_row = db.get(UserSettings, user.id)
    if settings_row is None:
        settings_row = UserSettings(user_id=user.id)
        db.add(settings_row)
        db.commit()
        db.refresh(settings_row)
    return MeResponse(
        user=_to_user_profile(user),
        settings=_serialize_user_settings(settings_row),
    )


@router.patch("/api/me/settings", response_model=UserSettingsResponse)
async def update_my_settings(
    payload: UserSettingsUpdate,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserSettingsResponse:
    """Update current user's language, script, TTS speed, or timezone preferences."""
    settings_row = db.get(UserSettings, user.id) or UserSettings(user_id=user.id)
    updates = payload.model_dump(exclude_none=True)
    if "voice_preferences" in updates:
        existing_prefs = json.loads(settings_row.voice_preferences_json or "{}")
        if not isinstance(existing_prefs, dict):
            existing_prefs = {}
        merged_prefs = {**existing_prefs, **updates.pop("voice_preferences")}
        settings_row.voice_preferences_json = json.dumps(merged_prefs)
    for field_name, value in updates.items():
        setattr(settings_row, field_name, value)
    db.add(settings_row)
    db.commit()
    db.refresh(settings_row)
    return _serialize_user_settings(settings_row)


@router.delete("/api/me", status_code=status.HTTP_204_NO_CONTENT)
async def delete_me(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> None:
    """Permanently delete user account, sessions, turns, and local audio files."""
    delete_user_and_media(db, user=user, data_dir=settings.data_dir)
