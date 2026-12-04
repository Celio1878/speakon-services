"""Loopback-gated mobile QR pairing and device secret management."""

from __future__ import annotations

import base64
import io
import socket
from datetime import datetime, timedelta

import segno
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlmodel import Session, select

from app.auth.deps import get_current_user, get_db, require_loopback
from app.core.config import Settings, get_settings
from app.core.security import generate_opaque_token, hash_token
from app.db.models import PairedDevice, PairingCode, User, utc_now

router = APIRouter(tags=["pairing"])

PAIRING_TTL_MINUTES = 10


class PairingStartResponse(BaseModel):
    """Single-use QR pairing payload generated on loopback."""

    code: str
    pairing_uri: str
    server_url: str
    qr_svg_data_uri: str
    expires_at: datetime


class PairingClaimRequest(BaseModel):
    """Mobile claim request exchanging a QR pairing code for a device secret."""

    code: str = Field(min_length=6, max_length=128)
    device_name: str = Field(default="Mobile Device", min_length=1, max_length=120)


class PairingClaimResponse(BaseModel):
    """Issued device credentials for X-SpeakOn-Device LAN requests."""

    device_id: str
    device_secret: str
    device_header: str
    name: str


class PairedDeviceSummary(BaseModel):
    """Paired device metadata."""

    id: str
    name: str
    last_seen_at: datetime | None
    created_at: datetime


def detect_lan_ip() -> str:
    """Detect local LAN IPv4 address without sending network packets (fallback 127.0.0.1)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("192.0.2.1", 80))
        ip = sock.getsockname()[0]
        return str(ip) if ip else "127.0.0.1"
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def create_pairing_challenge(db: Session, settings: Settings, *, user: User) -> PairingStartResponse:
    """Create a 10-minute single-use pairing challenge and QR SVG data URI."""
    now = utc_now()
    code = generate_opaque_token()[:12]
    expires_at = now + timedelta(minutes=PAIRING_TTL_MINUTES)

    db.add(PairingCode(user_id=user.id, code_hash=hash_token(code), expires_at=expires_at))
    db.commit()

    lan_ip = detect_lan_ip()
    server_url = f"http://{lan_ip}:{settings.port}"
    pairing_uri = f"speakon://pair?u={server_url}&c={code}"

    qr = segno.make(pairing_uri, error="m")
    svg_buf = io.BytesIO()
    qr.save(svg_buf, kind="svg", xmldecl=False, scale=5)
    svg_b64 = base64.b64encode(svg_buf.getvalue()).decode("ascii")

    return PairingStartResponse(
        code=code,
        pairing_uri=pairing_uri,
        server_url=server_url,
        qr_svg_data_uri=f"data:image/svg+xml;base64,{svg_b64}",
        expires_at=expires_at,
    )


@router.post("/api/pairing/start", response_model=PairingStartResponse, dependencies=[Depends(require_loopback)])
async def start_pairing(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> PairingStartResponse:
    """Generate a single-use QR pairing code (restricted strictly to loopback callers)."""
    return create_pairing_challenge(db, settings, user=user)


@router.post("/api/pairing/claim", response_model=PairingClaimResponse)
async def claim_pairing(payload: PairingClaimRequest, db: Session = Depends(get_db)) -> PairingClaimResponse:
    """Exchange a valid single-use pairing code for a paired-device secret."""
    now = utc_now()
    challenge = db.exec(
        select(PairingCode).where(
            PairingCode.code_hash == hash_token(payload.code.strip()),
            PairingCode.consumed_at == None,  # noqa: E711
        )
    ).first()
    if challenge is None or challenge.expires_at < now:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired pairing code")

    challenge.consumed_at = now
    db.add(challenge)

    raw_secret = generate_opaque_token()
    device = PairedDevice(
        user_id=challenge.user_id,
        name=payload.device_name.strip(),
        secret_hash=hash_token(raw_secret),
    )
    db.add(device)
    db.commit()
    db.refresh(device)

    return PairingClaimResponse(
        device_id=device.id,
        device_secret=raw_secret,
        device_header=f"{device.id}.{raw_secret}",
        name=device.name,
    )


@router.get("/api/pairing/devices", response_model=list[PairedDeviceSummary])
async def list_paired_devices(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[PairedDeviceSummary]:
    """List active paired mobile devices for the authenticated user."""
    rows = db.exec(
        select(PairedDevice).where(
            PairedDevice.user_id == user.id,
            PairedDevice.revoked_at == None,  # noqa: E711
        )
    ).all()
    return [
        PairedDeviceSummary(id=d.id, name=d.name, last_seen_at=d.last_seen_at, created_at=d.created_at) for d in rows
    ]


@router.delete("/api/pairing/devices/{device_id}", status_code=status.HTTP_204_NO_CONTENT)
async def revoke_paired_device(
    device_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> None:
    """Revoke a paired device secret."""
    device = db.get(PairedDevice, device_id)
    if device is None or device.user_id != user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Paired device not found")
    if device.revoked_at is None:
        device.revoked_at = utc_now()
        db.add(device)
        db.commit()
