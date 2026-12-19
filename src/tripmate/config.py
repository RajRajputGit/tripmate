"""Environment-driven runtime configuration and validation for TripMate."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from dotenv import load_dotenv

_PLACEHOLDER_KEYS = {
    "",
    "your-google-api-key-here",
    "your-api-key-here",
    "changeme",
    "replace-me",
}
_VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


@dataclass(frozen=True, slots=True)
class Settings:
    """Immutable runtime settings loaded from environment variables."""

    llm_provider: str = "google_genai"
    llm_model: str = "gemini-3.5-flash-lite"
    llm_api_key: str | None = None
    embedding_provider: str = "google_genai"
    embedding_model: str = "gemini-embedding-001"
    embedding_api_key: str | None = None
    data_dir: Path = Path("tripmate-destination-data")
    rag_top_k: int = 3
    rag_min_score: float = 0.35
    max_tool_iterations: int = 5
    timeout_seconds: float = 15.0
    log_level: str = "INFO"


def _parse_int(raw: str, name: str, minimum: int) -> int:
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return value


def _parse_float(
    raw: str,
    name: str,
    minimum: float,
    maximum: float | None = None,
    strict_min: bool = False,
) -> float:
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}.") from exc
    too_small = value <= minimum if strict_min else value < minimum
    if too_small:
        op = ">" if strict_min else ">="
        raise ValueError(f"{name} must be {op} {minimum}, got {value}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}.")
    return value


def _clean_secret(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def load_settings(
    env: Mapping[str, str] | None = None,
    *,
    load_dotenv_file: bool = True,
) -> Settings:
    """Load and validate TripMate settings from environment variables."""
    if env is None:
        if load_dotenv_file:
            load_dotenv(override=False)
        source: Mapping[str, str] = os.environ
    else:
        source = env

    llm_provider = (source.get("LLM_PROVIDER") or "google_genai").strip()
    llm_model = (source.get("LLM_MODEL") or "gemini-3.5-flash-lite").strip()
    embedding_provider = (source.get("EMBEDDING_PROVIDER") or "google_genai").strip()
    embedding_model = (source.get("EMBEDDING_MODEL") or "gemini-embedding-001").strip()

    llm_api_key = (
        _clean_secret(source.get("LLM_API_KEY"))
        or _clean_secret(source.get("GOOGLE_API_KEY"))
        or _clean_secret(source.get("GEMINI_API_KEY"))
    )
    embedding_api_key = _clean_secret(source.get("EMBEDDING_API_KEY")) or llm_api_key

    data_dir_raw = (source.get("TRIPMATE_DATA_DIR") or "tripmate-destination-data").strip()
    if not data_dir_raw:
        raise ValueError("TRIPMATE_DATA_DIR must not be empty.")

    rag_top_k = _parse_int(
        source.get("TRIPMATE_RAG_TOP_K") or "3",
        "TRIPMATE_RAG_TOP_K",
        minimum=1,
    )
    rag_min_score = _parse_float(
        source.get("TRIPMATE_RAG_MIN_SCORE") or "0.35",
        "TRIPMATE_RAG_MIN_SCORE",
        minimum=0.0,
        maximum=1.0,
    )
    max_tool_iterations = _parse_int(
        source.get("TRIPMATE_MAX_TOOL_ITERATIONS") or "5",
        "TRIPMATE_MAX_TOOL_ITERATIONS",
        minimum=1,
    )
    timeout_seconds = _parse_float(
        source.get("TRIPMATE_TIMEOUT_SECONDS") or "15",
        "TRIPMATE_TIMEOUT_SECONDS",
        minimum=0.0,
        strict_min=True,
    )

    log_level = (source.get("TRIPMATE_LOG_LEVEL") or "INFO").strip().upper()
    if log_level not in _VALID_LOG_LEVELS or not isinstance(
        getattr(logging, log_level, None), int
    ):
        raise ValueError(
            f"TRIPMATE_LOG_LEVEL must be one of {sorted(_VALID_LOG_LEVELS)}, got {log_level!r}."
        )

    return Settings(
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_api_key=llm_api_key,
        embedding_provider=embedding_provider,
        embedding_model=embedding_model,
        embedding_api_key=embedding_api_key,
        data_dir=Path(data_dir_raw),
        rag_top_k=rag_top_k,
        rag_min_score=rag_min_score,
        max_tool_iterations=max_tool_iterations,
        timeout_seconds=timeout_seconds,
        log_level=log_level,
    )


def _is_missing_or_placeholder(secret: str | None) -> bool:
    if secret is None:
        return True
    return secret.strip().lower() in _PLACEHOLDER_KEYS


def validate_live_credentials(settings: Settings) -> None:
    """Fail fast with a clear message if live LLM/embedding credentials are missing."""
    missing: list[str] = []
    if not settings.llm_provider:
        missing.append("LLM_PROVIDER")
    if not settings.llm_model:
        missing.append("LLM_MODEL")
    if _is_missing_or_placeholder(settings.llm_api_key):
        missing.append("GOOGLE_API_KEY (or GEMINI_API_KEY / LLM_API_KEY)")
    if not settings.embedding_provider:
        missing.append("EMBEDDING_PROVIDER")
    if not settings.embedding_model:
        missing.append("EMBEDDING_MODEL")
    if _is_missing_or_placeholder(settings.embedding_api_key):
        missing.append("EMBEDDING_API_KEY (or GOOGLE_API_KEY)")

    if missing:
        joined = ", ".join(missing)
        raise ValueError(
            f"Missing required live configuration: {joined}. "
            "Set them in your environment or local .env file (see .env.example)."
        )


def get_configured_secrets(settings: Settings | None) -> tuple[str, ...]:
    """Return distinct non-placeholder secret values for log redaction."""
    if settings is None:
        return ()
    candidates = [settings.llm_api_key, settings.embedding_api_key]
    secrets: list[str] = []
    for item in candidates:
        if item and not _is_missing_or_placeholder(item) and item not in secrets:
            secrets.append(item)
    return tuple(secrets)
