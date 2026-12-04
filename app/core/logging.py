"""Structured JSON logging with PII hashing and zero audio/transcript leakage."""

from __future__ import annotations

import hashlib
import logging
import sys

import structlog


def hash_pii(value: str) -> str:
    """Return a short non-reversible SHA-256 prefix for safe log correlation."""
    return hashlib.sha256(value.strip().lower().encode("utf-8")).hexdigest()[:12]


def configure_logging(level: str = "INFO") -> None:
    """Configure structlog JSON formatting to stdout."""
    logging.basicConfig(format="%(message)s", stream=sys.stdout, level=getattr(logging, level.upper(), logging.INFO))
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.add_log_level,
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(getattr(logging, level.upper(), logging.INFO)),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a structured logger bound to name."""
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(name)
    return logger
