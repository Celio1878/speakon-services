"""Passwordless OTP email delivery via local Mailpit SMTP or Resend HTTP API."""

from __future__ import annotations

from email.message import EmailMessage
from typing import Protocol

import aiosmtplib
import httpx

from app.core.config import Settings
from app.core.logging import get_logger, hash_pii

_log = get_logger(__name__)


class Mailer(Protocol):
    """Interface for delivering 6-digit OTP login emails."""

    async def send_otp(self, recipient: str, code: str) -> None:
        """Send a one-time verification code to recipient."""
        ...


class SMTPResendMailer:
    """Deliver OTP codes via Resend when configured, or local Mailpit SMTP ($0 default)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def send_otp(self, recipient: str, code: str) -> None:
        subject = "Your SpeakOn verification code"
        text_body = (
            f"Your SpeakOn login code is: {code}\n\n"
            "This code expires in 10 minutes and can only be used once.\n"
            "If you did not request this code, you can ignore this message."
        )

        if self._settings.resend_api_key:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(
                    "https://api.resend.com/emails",
                    headers={"Authorization": f"Bearer {self._settings.resend_api_key}"},
                    json={
                        "from": self._settings.mail_from,
                        "to": [recipient],
                        "subject": subject,
                        "text": text_body,
                    },
                )
                resp.raise_for_status()
            _log.info("otp_email_sent", transport="resend", recipient_hash=hash_pii(recipient))
            return

        msg = EmailMessage()
        msg["From"] = self._settings.mail_from
        msg["To"] = recipient
        msg["Subject"] = subject
        msg.set_content(text_body)

        await aiosmtplib.send(
            msg,
            hostname=self._settings.smtp_host,
            port=self._settings.smtp_port,
            timeout=10.0,
        )
        _log.info("otp_email_sent", transport="smtp", recipient_hash=hash_pii(recipient))
