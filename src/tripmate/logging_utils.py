"""Structured JSON logging and secret redaction for TripMate."""

from __future__ import annotations

import contextvars
import json
import logging
import re
import sys
from datetime import datetime, timezone
from typing import Any, TextIO

_RUN_ID_VAR: contextvars.ContextVar[str] = contextvars.ContextVar("tripmate_run_id", default="no-run")

_SENSITIVE_KEY_RE = re.compile(
    r"(api[_-]?key|token|secret|password|passwd|authorization|credential|auth)",
    re.IGNORECASE,
)
_SECRET_VALUE_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z\-_]{12,}"),
    re.compile(r"sk-[0-9A-Za-z\-_]{12,}"),
    re.compile(r"Bearer\s+[0-9A-Za-z\-_\.]+", re.IGNORECASE),
)

REDACTED = "[REDACTED]"


def get_run_id() -> str:
    """Return the active run_id from contextvars."""
    return _RUN_ID_VAR.get()


def set_run_id(run_id: str) -> contextvars.Token[str]:
    """Bind a run_id into the current execution context."""
    return _RUN_ID_VAR.set(run_id)


def reset_run_id(token: contextvars.Token[str]) -> None:
    """Restore the previous run_id context token."""
    _RUN_ID_VAR.reset(token)


def redact_secrets(value: Any, extra_secrets: tuple[str, ...] = ()) -> Any:
    """Recursively redact sensitive keys and raw secret strings."""
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if _SENSITIVE_KEY_RE.search(key_str):
                sanitized[key_str] = REDACTED
            else:
                sanitized[key_str] = redact_secrets(v, extra_secrets=extra_secrets)
        return sanitized

    if isinstance(value, list):
        return [redact_secrets(item, extra_secrets=extra_secrets) for item in value]

    if isinstance(value, tuple):
        return [redact_secrets(item, extra_secrets=extra_secrets) for item in value]

    if isinstance(value, str):
        text = value
        for secret in extra_secrets:
            if secret and secret in text:
                text = text.replace(secret, REDACTED)
        for pattern in _SECRET_VALUE_PATTERNS:
            text = pattern.sub(REDACTED, text)
        return text

    return value


class StructuredLogger:
    """Emit single-line redacted JSON event records matching SPEC.md §6.4."""

    def __init__(
        self,
        *,
        level: str = "INFO",
        stream: TextIO | None = None,
        extra_secrets: tuple[str, ...] = (),
    ) -> None:
        self._level_num = getattr(logging, level.upper(), logging.INFO)
        self._stream = stream if stream is not None else sys.stderr
        self._extra_secrets = extra_secrets

    def log_event(
        self,
        *,
        event: str,
        level: str = "INFO",
        tool_name: str | None = None,
        arguments: dict[str, Any] | None = None,
        status: str = "ok",
        duration_ms: float | None = None,
        detail: Any = "",
        run_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Format and emit one structured JSON log line if above configured level."""
        numeric_level = getattr(logging, level.upper(), logging.INFO)
        record = {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "level": level.upper(),
            "run_id": run_id or get_run_id(),
            "event": event,
            "tool_name": tool_name,
            "arguments": redact_secrets(arguments, extra_secrets=self._extra_secrets),
            "status": status,
            "duration_ms": round(duration_ms, 2) if duration_ms is not None else None,
            "detail": redact_secrets(detail, extra_secrets=self._extra_secrets),
        }
        if numeric_level < self._level_num:
            return None

        self._stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        self._stream.flush()
        return record
