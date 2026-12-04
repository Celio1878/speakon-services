"""Cryptographic helpers for OTP hashing, opaque session tokens, and loopback checks."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import secrets
from functools import lru_cache

from app.core.config import Settings
from app.core.logging import get_logger

_log = get_logger(__name__)


@lru_cache(maxsize=1)
def _ephemeral_dev_secret() -> str:
    _log.warning("secret_key_missing_using_ephemeral_key")
    return secrets.token_hex(32)


def get_signing_secret(settings: Settings) -> str:
    """Return configured SPEAKON_SECRET_KEY or an ephemeral dev secret."""
    if settings.secret_key:
        return settings.secret_key
    return _ephemeral_dev_secret()


def generate_otp_code() -> str:
    """Generate a cryptographically random 6-digit OTP string."""
    return f"{secrets.randbelow(1_000_000):06d}"


def hash_otp(secret_key: str, salt: str, code: str) -> str:
    """Compute salted HMAC-SHA256 digest of a 6-digit OTP code."""
    msg = f"{salt}:{code}".encode()
    return hmac.new(secret_key.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def verify_otp(secret_key: str, salt: str, code: str, expected_hash: str) -> bool:
    """Constant-time verification of an OTP code against its stored HMAC digest."""
    computed = hash_otp(secret_key, salt, code)
    return hmac.compare_digest(computed, expected_hash)


def generate_opaque_token() -> str:
    """Generate a high-entropy URL-safe opaque token."""
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    """Compute SHA-256 hex digest for storing session/device/pairing tokens."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def is_loopback_host(host: str | None) -> bool:
    """Return True only for genuine loopback or Starlette TestClient hosts."""
    if not host:
        return False
    normalized = host.strip().lower()
    if normalized in {"localhost", "testclient"}:
        return True
    try:
        ip = ipaddress.ip_address(normalized)
        return ip.is_loopback
    except ValueError:
        return False
