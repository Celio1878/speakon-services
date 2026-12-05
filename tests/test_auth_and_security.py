"""Security & auth tests: OTP brute-force, refresh reuse revocation, OIDC JWKS, LAN device auth."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from app.auth.oauth import APPLE_ISSUER, GOOGLE_ISSUERS, OAuthVerifier
from app.db.models import EmailOtpCode
from tests.conftest import build_test_app, build_test_settings, login_via_otp


@dataclass
class _StaticSigningKey:
    key: object


class _StaticJWKS:
    def __init__(self, public_key: object) -> None:
        self._key = _StaticSigningKey(public_key)

    def get_signing_key_from_jwt(self, token: str) -> _StaticSigningKey:
        return self._key


def test_email_otp_brute_force_lockout_and_new_code_invalidates_old(tmp_path: Path) -> None:
    app, mailer = build_test_app(tmp_path)
    client = TestClient(app)

    assert client.post("/api/auth/email/start", json={"email": "user1@example.invalid"}).status_code == 202
    first_code = mailer.sent[-1][1]

    # Starting a new challenge invalidates the previous code.
    assert client.post("/api/auth/email/start", json={"email": "user1@example.invalid"}).status_code == 202
    second_code = mailer.sent[-1][1]
    assert (
        client.post("/api/auth/email/verify", json={"email": "user1@example.invalid", "code": first_code}).status_code
        == 401
    )

    wrong_code = "000000" if second_code != "000000" else "999999"
    for _ in range(5):
        resp = client.post("/api/auth/email/verify", json={"email": "user1@example.invalid", "code": wrong_code})
        assert resp.status_code == 401

    # Even the valid second code is now locked out after 5 failed attempts.
    locked = client.post("/api/auth/email/verify", json={"email": "user1@example.invalid", "code": second_code})
    assert locked.status_code == 401


def test_email_otp_rate_limit_and_expiry(tmp_path: Path) -> None:
    app, mailer = build_test_app(tmp_path)
    client = TestClient(app)

    for _ in range(5):
        assert client.post("/api/auth/email/start", json={"email": "ratelimit@example.invalid"}).status_code == 202
    # 6th request within 1 hour triggers 429.
    assert client.post("/api/auth/email/start", json={"email": "ratelimit@example.invalid"}).status_code == 429

    # Verify expired OTP fails even with correct digits.
    code = mailer.sent[-1][1]
    with Session(app.state.engine) as db:
        row = db.exec(select(EmailOtpCode).where(EmailOtpCode.email == "ratelimit@example.invalid")).all()[-1]
        row.expires_at = datetime.now(UTC) - timedelta(minutes=1)
        db.add(row)
        db.commit()
    assert (
        client.post("/api/auth/email/verify", json={"email": "ratelimit@example.invalid", "code": code}).status_code
        == 401
    )


def test_refresh_token_rotation_and_reuse_revokes_family(tmp_path: Path) -> None:
    app, mailer = build_test_app(tmp_path)
    client = TestClient(app)

    tokens_1 = login_via_otp(client, mailer)
    rot_resp = client.post("/api/auth/refresh", json={"refresh_token": tokens_1["refresh_token"]})
    assert rot_resp.status_code == 200
    tokens_2 = rot_resp.json()
    assert tokens_2["refresh_token"] != tokens_1["refresh_token"]

    # New access token works before reuse attack.
    assert client.get("/api/me", headers={"Authorization": f"Bearer {tokens_2['access_token']}"}).status_code == 200

    # Reusing the ALREADY rotated refresh token revokes the entire session family.
    reuse_resp = client.post("/api/auth/refresh", json={"refresh_token": tokens_1["refresh_token"]})
    assert reuse_resp.status_code == 401

    # tokens_2 must now ALSO be revoked!
    assert client.post("/api/auth/refresh", json={"refresh_token": tokens_2["refresh_token"]}).status_code == 401
    assert client.get("/api/me", headers={"Authorization": f"Bearer {tokens_2['access_token']}"}).status_code == 401


def test_oauth_providers_env_gated_and_jwks_verification(tmp_path: Path) -> None:
    # Disabled by default when keys missing.
    app_no_oauth, _ = build_test_app(tmp_path / "no_oauth")
    c_off = TestClient(app_no_oauth)
    assert c_off.get("/api/auth/providers").json() == {"email_otp": True, "apple": False, "google": False}
    assert c_off.post("/api/auth/apple", json={"id_token": "x" * 20}).status_code == 503
    assert c_off.post("/api/auth/google", json={"id_token": "x" * 20}).status_code == 503

    # Real RSA keypair signing valid & negative Apple/Google OIDC JWTs.
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub = priv.public_key()
    cfg = build_test_settings(
        tmp_path / "oauth",
        apple_client_id="com.aldeon.speakon",
        google_client_ids=["google-client-1"],
    )
    verifier = OAuthVerifier(cfg, apple_jwks=_StaticJWKS(pub), google_jwks=_StaticJWKS(pub))
    app, _ = build_test_app(tmp_path / "oauth", settings=cfg, oauth_verifier=verifier)
    client = TestClient(app)

    assert client.get("/api/auth/providers").json() == {"email_otp": True, "apple": True, "google": True}

    now = datetime.now(UTC)
    apple_ok = jwt.encode(
        {
            "iss": APPLE_ISSUER,
            "aud": "com.aldeon.speakon",
            "sub": "apple-sub-1",
            "email": "apple-user@example.invalid",
            "email_verified": True,
            "nonce": "n-123",
            "exp": now + timedelta(minutes=5),
        },
        priv,
        algorithm="RS256",
    )
    assert (
        client.post(
            "/api/auth/apple",
            json={"id_token": apple_ok, "nonce": "n-123", "display_name": "Apple Learner"},
        ).status_code
        == 200
    )

    # Nonce mismatch rejected
    assert client.post("/api/auth/apple", json={"id_token": apple_ok, "nonce": "wrong"}).status_code == 401

    # Google unverified email rejected
    google_unverified = jwt.encode(
        {
            "iss": GOOGLE_ISSUERS[0],
            "aud": "google-client-1",
            "sub": "g-sub-1",
            "email": "g-user@example.invalid",
            "email_verified": False,
            "exp": now + timedelta(minutes=5),
        },
        priv,
        algorithm="RS256",
    )
    assert client.post("/api/auth/google", json={"id_token": google_unverified}).status_code == 401

    # Google wrong audience rejected
    google_wrong_aud = jwt.encode(
        {
            "iss": GOOGLE_ISSUERS[0],
            "aud": "wrong-client",
            "sub": "g-sub-1",
            "email": "g-user@example.invalid",
            "email_verified": True,
            "exp": now + timedelta(minutes=5),
        },
        priv,
        algorithm="RS256",
    )
    assert client.post("/api/auth/google", json={"id_token": google_wrong_aud}).status_code == 401


def test_lan_device_auth_and_pairing_loopback_guard(tmp_path: Path) -> None:
    app, mailer = build_test_app(tmp_path)
    loopback_client = TestClient(app, client=("127.0.0.1", 50000))
    lan_client = TestClient(app, client=("192.0.2.55", 50000))

    tokens = login_via_otp(loopback_client, mailer)
    auth_headers = {"Authorization": f"Bearer {tokens['access_token']}"}

    # Non-loopback without paired-device secret is rejected with 401 on protected/normal routes.
    assert lan_client.get("/api/me", headers=auth_headers).status_code == 401
    # Non-loopback calling /api/pairing/start is rejected (401 before device auth, 403 even with device auth).
    assert lan_client.post("/api/pairing/start", headers=auth_headers).status_code == 401

    # Loopback starts pairing, mobile claims on LAN (/api/pairing/claim is LAN-exempt).
    pair_start = loopback_client.post("/api/pairing/start", headers=auth_headers)
    assert pair_start.status_code == 200
    pair_body = pair_start.json()
    assert pair_body["qr_svg_data_uri"].startswith("data:image/svg+xml;base64,")

    claim_resp = lan_client.post("/api/pairing/claim", json={"code": pair_body["code"], "device_name": "Pixel 9"})
    assert claim_resp.status_code == 200
    device_header = claim_resp.json()["device_header"]
    device_id = claim_resp.json()["device_id"]

    # Claiming same code twice fails.
    assert lan_client.post("/api/pairing/claim", json={"code": pair_body["code"]}).status_code == 401

    # With X-SpeakOn-Device + Bearer token, LAN requests succeed.
    lan_headers = {**auth_headers, "X-SpeakOn-Device": device_header}
    assert lan_client.get("/api/me", headers=lan_headers).status_code == 200
    # Even with valid device header, non-loopback is blocked from /api/pairing/start with 403!
    assert lan_client.post("/api/pairing/start", headers=lan_headers).status_code == 403

    # Revoking device immediately blocks subsequent LAN calls.
    assert loopback_client.delete(f"/api/pairing/devices/{device_id}", headers=auth_headers).status_code == 204
    assert lan_client.get("/api/me", headers=lan_headers).status_code == 401


def test_delete_account_cascades_db_and_audio_files(tmp_path: Path) -> None:
    app, mailer = build_test_app(tmp_path)
    client = TestClient(app)

    tokens = login_via_otp(client, mailer)
    headers = {"Authorization": f"Bearer {tokens['access_token']}"}
    user_id = tokens["user"]["id"]

    sess_resp = client.post("/api/sessions", json={"target_language": "zh"}, headers=headers)
    session_id = sess_resp.json()["id"]
    turn_resp = client.post(f"/api/sessions/{session_id}/turn", data={"text": "你好"}, headers=headers)
    assert turn_resp.status_code == 200

    user_audio_dir = tmp_path / "audio" / user_id
    assert user_audio_dir.is_dir()

    assert client.delete("/api/me", headers=headers).status_code == 204
    assert not user_audio_dir.exists()
    assert client.get("/api/me", headers=headers).status_code == 401


def test_cors_and_pna_allow_localhost_3000_and_reject_untrusted_origin(tmp_path: Path) -> None:
    app, _ = build_test_app(tmp_path)
    client = TestClient(app)

    for origin in ("http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:5173"):
        preflight = client.options(
            "/health/ready",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Private-Network": "true",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == origin
        assert preflight.headers.get("access-control-allow-private-network") == "true"

    evil = client.options(
        "/health/ready",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Private-Network": "true",
        },
    )
    assert evil.status_code == 400
    assert "access-control-allow-private-network" not in evil.headers
