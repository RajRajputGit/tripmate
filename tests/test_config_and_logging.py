"""Unit tests for configuration loading, validation, and redacted JSON logging."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from tripmate.config import (
    Settings,
    get_configured_secrets,
    load_settings,
    validate_live_credentials,
)
from tripmate.logging_utils import REDACTED, StructuredLogger, reset_run_id, set_run_id


def test_load_settings_defaults() -> None:
    settings = load_settings({}, load_dotenv_file=False)
    assert settings.llm_provider == "google_genai"
    assert settings.llm_model == "gemini-3.5-flash-lite"
    assert settings.embedding_provider == "google_genai"
    assert settings.embedding_model == "gemini-embedding-001"
    assert settings.llm_api_key is None
    assert settings.embedding_api_key is None
    assert settings.data_dir == Path("tripmate-destination-data")
    assert settings.rag_top_k == 3
    assert settings.rag_min_score == 0.35
    assert settings.max_tool_iterations == 5
    assert settings.timeout_seconds == 15.0
    assert settings.log_level == "INFO"


def test_load_settings_overrides_and_key_fallback() -> None:
    settings = load_settings(
        {
            "GOOGLE_API_KEY": "AIzaFakeSecretKey1234567890",
            "TRIPMATE_DATA_DIR": "/tmp/custom-guides",
            "TRIPMATE_RAG_TOP_K": "4",
            "TRIPMATE_RAG_MIN_SCORE": "0.5",
            "TRIPMATE_MAX_TOOL_ITERATIONS": "7",
            "TRIPMATE_TIMEOUT_SECONDS": "20.5",
            "TRIPMATE_LOG_LEVEL": "debug",
        },
        load_dotenv_file=False,
    )
    assert settings.llm_api_key == "AIzaFakeSecretKey1234567890"
    assert settings.embedding_api_key == "AIzaFakeSecretKey1234567890"
    assert settings.data_dir == Path("/tmp/custom-guides")
    assert settings.rag_top_k == 4
    assert settings.rag_min_score == 0.5
    assert settings.max_tool_iterations == 7
    assert settings.timeout_seconds == 20.5
    assert settings.log_level == "DEBUG"


@pytest.mark.parametrize(
    ("env", "match"),
    [
        ({"TRIPMATE_RAG_TOP_K": "0"}, "TRIPMATE_RAG_TOP_K"),
        ({"TRIPMATE_RAG_TOP_K": "abc"}, "TRIPMATE_RAG_TOP_K"),
        ({"TRIPMATE_RAG_MIN_SCORE": "1.5"}, "TRIPMATE_RAG_MIN_SCORE"),
        ({"TRIPMATE_RAG_MIN_SCORE": "-0.1"}, "TRIPMATE_RAG_MIN_SCORE"),
        ({"TRIPMATE_MAX_TOOL_ITERATIONS": "0"}, "TRIPMATE_MAX_TOOL_ITERATIONS"),
        ({"TRIPMATE_TIMEOUT_SECONDS": "0"}, "TRIPMATE_TIMEOUT_SECONDS"),
        ({"TRIPMATE_LOG_LEVEL": "VERBOSE"}, "TRIPMATE_LOG_LEVEL"),
    ],
)
def test_load_settings_rejects_invalid_bounds(env: dict[str, str], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        load_settings(env, load_dotenv_file=False)


def test_validate_live_credentials_rejects_missing_or_placeholder() -> None:
    missing = Settings(llm_api_key=None, embedding_api_key=None)
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        validate_live_credentials(missing)

    placeholder = Settings(
        llm_api_key="your-google-api-key-here",
        embedding_api_key="your-google-api-key-here",
    )
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        validate_live_credentials(placeholder)


def test_get_configured_secrets_filters_placeholders() -> None:
    settings = Settings(
        llm_api_key="secret-chat-key",
        embedding_api_key="your-google-api-key-here",
    )
    assert get_configured_secrets(settings) == ("secret-chat-key",)


def test_structured_logger_emits_valid_redacted_json() -> None:
    stream = io.StringIO()
    raw_secret = "custom-super-secret-value-999"
    logger = StructuredLogger(
        level="INFO",
        stream=stream,
        extra_secrets=(raw_secret,),
    )

    token = set_run_id("run-abc123")
    try:
        logger.log_event(
            event="tool_call",
            level="INFO",
            tool_name="get_weather_forecast",
            arguments={
                "city": "Bangkok",
                "api_key": "should-never-appear",
                "Authorization": "Bearer top-secret-token-xyz",
            },
            status="error",
            duration_ms=12.345,
            detail=f"Failure with {raw_secret} and AIzaFakeGoogleKey1234567890",
        )
    finally:
        reset_run_id(token)

    lines = stream.getvalue().strip().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])

    assert payload["run_id"] == "run-abc123"
    assert payload["level"] == "INFO"
    assert payload["event"] == "tool_call"
    assert payload["tool_name"] == "get_weather_forecast"
    assert payload["status"] == "error"
    assert payload["duration_ms"] == 12.35
    assert payload["arguments"]["city"] == "Bangkok"
    assert payload["arguments"]["api_key"] == REDACTED
    assert payload["arguments"]["Authorization"] == REDACTED
    assert raw_secret not in lines[0]
    assert "AIzaFakeGoogleKey" not in lines[0]
    assert "should-never-appear" not in lines[0]
    assert "top-secret-token-xyz" not in lines[0]


def test_structured_logger_respects_level_threshold() -> None:
    stream = io.StringIO()
    logger = StructuredLogger(level="WARNING", stream=stream)
    emitted = logger.log_event(event="agent_decision", level="INFO", detail="skipped")
    assert emitted is None
    assert stream.getvalue() == ""
