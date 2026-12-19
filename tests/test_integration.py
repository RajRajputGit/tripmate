"""End-to-end live integration and RAG calibration tests (Tier 3 — live APIs required)."""

from __future__ import annotations

import io
import json

import pytest

from tripmate.agent.orchestrator import TripMateOrchestrator, build_chat_model
from tripmate.config import get_configured_secrets, load_settings, validate_live_credentials
from tripmate.logging_utils import StructuredLogger
from tripmate.services.rag_service import RAGService, build_embedder
from tripmate.services.weather_service import WeatherService
from tripmate.tools.definitions import build_tools


@pytest.mark.live
def test_live_rag_retrieval_calibration_and_unlisted_rejection(live_settings) -> None:
    embedder = build_embedder(live_settings)
    rag = RAGService(
        data_dir=live_settings.data_dir,
        embedder=embedder,
        top_k=live_settings.rag_top_k,
        min_score=live_settings.rag_min_score,
    )
    assert rag.build_index() == 20

    checks = [
        ("Tokyo visa requirements", "Tokyo, Japan", "VISA & ENTRY"),
        ("Tokyo local customs bowing", "Tokyo, Japan", "LOCAL CUSTOMS"),
        ("Bangkok best time to visit", "Bangkok, Thailand", "BEST TIME TO VISIT"),
        ("Barcelona packing tips", "Barcelona, Spain", "PACKING TIPS"),
        ("Reykjavik safety and health", "Reykjavik, Iceland", "SAFETY & HEALTH"),
    ]
    for query, expected_city, expected_section in checks:
        scored = rag.search_with_scores(query)
        assert scored, f"Expected live RAG matches for {query!r}"
        top_doc, top_score = scored[0]
        assert f"[City: {expected_city} | Section: {expected_section}]" in top_doc
        assert top_score >= live_settings.rag_min_score

    assert rag.search("Cairo visa rules") == []
    assert rag.search("Sydney packing tips") == []


@pytest.mark.live
def test_end_to_end_multi_tool_packing_flow_and_log_hygiene(live_settings) -> None:
    stream = io.StringIO()
    secrets = get_configured_secrets(live_settings)
    logger = StructuredLogger(
        level="INFO",
        stream=stream,
        extra_secrets=secrets,
    )

    embedder = build_embedder(live_settings)
    rag = RAGService(
        data_dir=live_settings.data_dir,
        embedder=embedder,
        top_k=live_settings.rag_top_k,
        min_score=live_settings.rag_min_score,
    )
    rag.build_index()
    weather = WeatherService()
    tools, _ = build_tools(rag, weather, logger=logger)
    chat_model = build_chat_model(live_settings)

    orchestrator = TripMateOrchestrator(
        settings=live_settings,
        chat_model=chat_model,
        tools=tools,
        logger=logger,
    )

    response = orchestrator.run(
        "I'm visiting Reykjavik in December—what should I pack?"
    )
    assert response.status == "ok"
    assert set(response.tools_called) == {
        "search_destination_guide",
        "get_weather_forecast",
    }

    lowered = response.answer.lower()
    assert any(term in lowered for term in ("waterproof", "windproof", "warm", "gloves", "hat", "footwear"))
    assert any(term in lowered for term in ("-3", "2°c", "2 °c", "cold", "snow", "daylight"))

    event_types = [step.event_type for step in response.trace]
    assert "decision" in event_types
    assert "tool_call" in event_types
    assert "tool_result" in event_types
    assert event_types[-1] == "final_response"

    raw_logs = stream.getvalue().strip()
    assert raw_logs
    log_lines = raw_logs.splitlines()
    for line in log_lines:
        parsed = json.loads(line)
        assert "run_id" in parsed and parsed["run_id"] != "no-run"
        for secret in secrets:
            assert secret not in line


@pytest.mark.live
def test_multi_tool_partial_failure_degrades_gracefully() -> None:
    settings = load_settings()
    try:
        validate_live_credentials(settings)
    except ValueError as exc:
        pytest.fail(f"Live test requires valid credentials: {exc}", pytrace=False)

    stream = io.StringIO()
    secrets = get_configured_secrets(settings)
    logger = StructuredLogger(level="INFO", stream=stream, extra_secrets=secrets)

    class FailingWeatherService(WeatherService):
        def get_forecast(self, city: str, date_or_month: str) -> dict:
            raise RuntimeError("Simulated weather service outage")

    embedder = build_embedder(settings)
    rag = RAGService(
        data_dir=settings.data_dir,
        embedder=embedder,
        top_k=settings.rag_top_k,
        min_score=settings.rag_min_score,
    )
    rag.build_index()
    tools, _ = build_tools(rag, FailingWeatherService(), logger=logger)
    chat_model = build_chat_model(settings)

    orchestrator = TripMateOrchestrator(
        settings=settings,
        chat_model=chat_model,
        tools=tools,
        logger=logger,
    )

    response = orchestrator.run("What should I pack for Tokyo in October?")
    assert response.status == "ok"
    assert "search_destination_guide" in response.tools_called
    assert "get_weather_forecast" in response.tools_called

    lowered = response.answer.lower()
    assert any(term in lowered for term in ("layer", "walking shoes", "tokyo"))
    assert any(term in lowered for term in ("weather", "unavailable", "failed", "could not", "unable"))

    records = [json.loads(line) for line in stream.getvalue().strip().splitlines()]
    assert any(r["event"] == "error" and r["tool_name"] == "get_weather_forecast" for r in records)
