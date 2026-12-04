"""Apple and Google OIDC ID token verification against JWKS."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Protocol

import jwt

from app.core.config import Settings

APPLE_ISSUER = "https://appleid.apple.com"
APPLE_JWKS_URL = "https://appleid.apple.com/auth/keys"
GOOGLE_ISSUERS = ("https://accounts.google.com", "accounts.google.com")
GOOGLE_JWKS_URL = "https://www.googleapis.com/oauth2/v3/certs"


@dataclass(frozen=True, slots=True)
class OAuthClaims:
    """Verified identity claims extracted from Apple or Google ID token."""

    provider: str
    subject: str
    email: str
    display_name: str | None = None


class OAuthVerifierProtocol(Protocol):
    """Interface for Apple/Google OIDC ID token verification."""

    async def verify_apple(self, id_token: str, *, nonce: str | None = None) -> OAuthClaims: ...

    async def verify_google(self, id_token: str) -> OAuthClaims: ...


class JWKSKeyResolver(Protocol):
    """Callable protocol matching PyJWKClient.get_signing_key_from_jwt."""

    def get_signing_key_from_jwt(self, token: str) -> Any: ...


class OAuthVerifier:
    """Verify Apple and Google OIDC JWTs using cached JWKS endpoints."""

    def __init__(
        self,
        settings: Settings,
        *,
        apple_jwks: JWKSKeyResolver | None = None,
        google_jwks: JWKSKeyResolver | None = None,
    ) -> None:
        self._settings = settings
        self._apple_jwks: JWKSKeyResolver = apple_jwks or jwt.PyJWKClient(APPLE_JWKS_URL, cache_keys=True)
        self._google_jwks: JWKSKeyResolver = google_jwks or jwt.PyJWKClient(GOOGLE_JWKS_URL, cache_keys=True)

    async def verify_apple(self, id_token: str, *, nonce: str | None = None) -> OAuthClaims:
        """Verify Sign in with Apple identity JWT."""
        if not self._settings.apple_client_id:
            raise ValueError("Sign in with Apple is not configured")

        signing_key = await asyncio.to_thread(self._apple_jwks.get_signing_key_from_jwt, id_token)
        claims = jwt.decode(
            id_token,
            signing_key.key,
            algorithms=["RS256", "ES256"],
            audience=self._settings.apple_client_id,
            issuer=APPLE_ISSUER,
            options={"require": ["exp", "sub", "iss", "aud"]},
        )
        if nonce is not None and claims.get("nonce") != nonce:
            raise ValueError("Apple ID token nonce mismatch")

        email = str(claims.get("email", "")).strip().lower()
        email_verified = claims.get("email_verified", True)
        if not email or email_verified in (False, "false", "False"):
            raise ValueError("Apple ID token missing verified email")

        return OAuthClaims(
            provider="apple",
            subject=str(claims["sub"]),
            email=email,
            display_name=None,
        )

    async def verify_google(self, id_token: str) -> OAuthClaims:
        """Verify Google OAuth 2.0 ID token."""
        if not self._settings.google_client_ids:
            raise ValueError("Sign in with Google is not configured")

        signing_key = await asyncio.to_thread(self._google_jwks.get_signing_key_from_jwt, id_token)
        claims = jwt.decode(
            id_token,
            signing_key.key,
            algorithms=["RS256"],
            audience=self._settings.google_client_ids,
            issuer=list(GOOGLE_ISSUERS),
            options={"require": ["exp", "sub", "iss", "aud"]},
        )
        if claims.get("email_verified") is not True:
            raise ValueError("Google ID token email is not verified")
        email = str(claims.get("email", "")).strip().lower()
        if not email:
            raise ValueError("Google ID token missing email")

        name = claims.get("name")
        return OAuthClaims(
            provider="google",
            subject=str(claims["sub"]),
            email=email,
            display_name=str(name).strip() if isinstance(name, str) and name.strip() else None,
        )
