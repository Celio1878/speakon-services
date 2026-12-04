"""Authentication business logic: Email OTP, OAuth linking, and rotating token families."""

from __future__ import annotations

import secrets
import shutil
from datetime import timedelta
from pathlib import Path

from fastapi import HTTPException, status
from sqlmodel import Session, select

from app.auth.mailer import Mailer
from app.auth.oauth import OAuthClaims
from app.core.config import Settings
from app.core.logging import get_logger, hash_pii
from app.core.security import (
    generate_opaque_token,
    generate_otp_code,
    get_signing_secret,
    hash_otp,
    hash_token,
    verify_otp,
)
from app.db.models import (
    AuthIdentity,
    AuthSession,
    EmailOtpCode,
    User,
    UserSettings,
    new_uuid,
    utc_now,
)

OTP_TTL_MINUTES = 10
ACCESS_TTL_SECONDS = 3600
REFRESH_TTL_DAYS = 60

_log = get_logger(__name__)


def normalize_email(email: str) -> str:
    """Normalize an email address consistently."""
    return email.strip().lower()


async def start_email_otp(db: Session, mailer: Mailer, settings: Settings, *, email: str) -> None:
    """Invalidate older active OTP challenges, store HMAC digest, and send 6-digit code."""
    normalized = normalize_email(email)
    now = utc_now()

    active_codes = db.exec(
        select(EmailOtpCode).where(
            EmailOtpCode.email == normalized,
            EmailOtpCode.consumed_at == None,  # noqa: E711
        )
    ).all()
    for row in active_codes:
        row.consumed_at = now
        db.add(row)

    code = generate_otp_code()
    salt = secrets.token_hex(16)
    secret_key = get_signing_secret(settings)
    challenge = EmailOtpCode(
        email=normalized,
        salt=salt,
        code_hash=hash_otp(secret_key, salt, code),
        expires_at=now + timedelta(minutes=OTP_TTL_MINUTES),
    )
    db.add(challenge)
    db.commit()

    await mailer.send_otp(normalized, code)


def _get_or_create_user(
    db: Session,
    *,
    provider: str,
    subject: str,
    email: str,
    display_name: str | None = None,
) -> User:
    normalized_email = normalize_email(email)
    identity = db.exec(
        select(AuthIdentity).where(AuthIdentity.provider == provider, AuthIdentity.subject == subject)
    ).first()
    if identity is not None:
        user = db.get(User, identity.user_id)
        if user is not None:
            return user

    user = db.exec(select(User).where(User.email == normalized_email)).first()
    if user is None:
        user = User(email=normalized_email, display_name=display_name)
        db.add(user)
        db.flush()
        db.add(UserSettings(user_id=user.id))
    elif display_name and not user.display_name:
        user.display_name = display_name
        user.updated_at = utc_now()
        db.add(user)

    if identity is None:
        db.add(AuthIdentity(user_id=user.id, provider=provider, subject=subject, email=normalized_email))
    db.flush()
    return user


def _issue_session(
    db: Session,
    user: User,
    *,
    family_id: str | None = None,
    device_id: str | None = None,
) -> tuple[str, str, AuthSession]:
    now = utc_now()
    access_token = generate_opaque_token()
    refresh_token = generate_opaque_token()
    session_row = AuthSession(
        user_id=user.id,
        family_id=family_id or new_uuid(),
        device_id=device_id,
        access_token_hash=hash_token(access_token),
        refresh_token_hash=hash_token(refresh_token),
        access_expires_at=now + timedelta(seconds=ACCESS_TTL_SECONDS),
        refresh_expires_at=now + timedelta(days=REFRESH_TTL_DAYS),
    )
    db.add(session_row)
    db.commit()
    db.refresh(user)
    return access_token, refresh_token, session_row


def verify_email_otp(
    db: Session,
    settings: Settings,
    *,
    email: str,
    code: str,
    device_id: str | None = None,
) -> tuple[User, str, str]:
    """Verify a 6-digit OTP code with constant-time comparison and 5-attempt lockout."""
    normalized = normalize_email(email)
    now = utc_now()
    challenge = db.exec(
        select(EmailOtpCode)
        .where(
            EmailOtpCode.email == normalized,
            EmailOtpCode.consumed_at == None,  # noqa: E711
        )
        .order_by(EmailOtpCode.created_at.desc())  # type: ignore[attr-defined]
    ).first()

    if challenge is None or challenge.expires_at < now or challenge.attempts >= challenge.max_attempts:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired verification code")

    secret_key = get_signing_secret(settings)
    if not verify_otp(secret_key, challenge.salt, code.strip(), challenge.code_hash):
        challenge.attempts += 1
        if challenge.attempts >= challenge.max_attempts:
            challenge.consumed_at = now
        db.add(challenge)
        db.commit()
        _log.warning("otp_verify_failed", email_hash=hash_pii(normalized), attempts=challenge.attempts)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired verification code")

    challenge.consumed_at = now
    db.add(challenge)
    user = _get_or_create_user(db, provider="email_otp", subject=normalized, email=normalized)
    access_token, refresh_token, _ = _issue_session(db, user, device_id=device_id)
    _log.info("auth_login_success", provider="email_otp", user_id=user.id)
    return user, access_token, refresh_token


def login_with_oauth(
    db: Session,
    claims: OAuthClaims,
    *,
    device_id: str | None = None,
) -> tuple[User, str, str]:
    """Link or create user for verified Apple/Google claims and issue rotating session."""
    user = _get_or_create_user(
        db,
        provider=claims.provider,
        subject=claims.subject,
        email=claims.email,
        display_name=claims.display_name,
    )
    access_token, refresh_token, _ = _issue_session(db, user, device_id=device_id)
    _log.info("auth_login_success", provider=claims.provider, user_id=user.id)
    return user, access_token, refresh_token


def rotate_refresh_session(db: Session, *, refresh_token: str) -> tuple[User, str, str]:
    """Rotate refresh token; revoke entire token family if reuse of a rotated token is detected."""
    token_digest = hash_token(refresh_token)
    session_row = db.exec(select(AuthSession).where(AuthSession.refresh_token_hash == token_digest)).first()
    if session_row is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid refresh token")

    now = utc_now()
    if session_row.revoked_at is not None:
        family_rows = db.exec(select(AuthSession).where(AuthSession.family_id == session_row.family_id)).all()
        for row in family_rows:
            if row.revoked_at is None:
                row.revoked_at = now
                db.add(row)
        db.commit()
        _log.warning("refresh_token_reuse_revoked_family", family_id=session_row.family_id)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh token reuse detected")

    if session_row.refresh_expires_at < now:
        session_row.revoked_at = now
        db.add(session_row)
        db.commit()
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh token expired")

    user = db.get(User, session_row.user_id)
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found")

    session_row.revoked_at = now
    db.add(session_row)
    access_token, new_refresh_token, _ = _issue_session(
        db,
        user,
        family_id=session_row.family_id,
        device_id=session_row.device_id,
    )
    return user, access_token, new_refresh_token


def revoke_access_session(db: Session, *, access_token: str) -> None:
    """Revoke the active session associated with access_token."""
    session_row = db.exec(select(AuthSession).where(AuthSession.access_token_hash == hash_token(access_token))).first()
    if session_row is not None and session_row.revoked_at is None:
        session_row.revoked_at = utc_now()
        db.add(session_row)
        db.commit()


def delete_user_and_media(db: Session, *, user: User, data_dir: Path) -> None:
    """Delete user account (cascading all DB records) and local audio artifacts."""
    user_audio_dir = (data_dir / "audio" / user.id).resolve()
    db.delete(user)
    db.commit()
    if user_audio_dir.is_dir():
        shutil.rmtree(user_audio_dir, ignore_errors=True)
