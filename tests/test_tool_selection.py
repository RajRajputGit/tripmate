"""Tool-selection routing tests (Tier 2 — live LLM required per SPEC.md Q-7)."""

from __future__ import annotations

import pytest
from langchain_core.tools import BaseTool

from tripmate.agent.orchestrator import TripMateOrchestrator, build_chat_model
from tripmate.config import get_configured_secrets, load_settings, validate_live_credentials
from tripmate.logging_utils import StructuredLogger
from tripmate.services.weather_service import WeatherService
from tripmate.tools.definitions import build_tools


class _UnusedModel:
    """Stub chat model verifying pre-graph validation never calls the LLM."""

    def bind_tools(self, tools: list[BaseTool]) -> "_UnusedModel":
        return self

    def invoke(self, messages):  # pragma: no cover - must never be called
        raise AssertionError("LLM must not be invoked for empty/whitespace input.")


@pytest.fixture(scope="module")
def live_orchestrator(live_rag_service) -> TripMateOrchestrator:
    settings = load_settings()
    try:
        validate_live_credentials(settings)
    except ValueError as exc:
        pytest.fail(f"Live test requires valid credentials: {exc}", pytrace=False)
    logger = StructuredLogger(
        level=settings.log_level,
        extra_secrets=get_configured_secrets(settings),
    )
    tools, _ = build_tools(live_rag_service, WeatherService(), logger=logger)
    return TripMateOrchestrator(
        settings=settings,
        chat_model=build_chat_model(settings),
        tools=tools,
        logger=logger,
    )


def test_empty_input_rejected_before_llm_call() -> None:
    settings = load_settings({}, load_dotenv_file=False)
    orchestrator = TripMateOrchestrator(
        settings=settings,
        chat_model=_UnusedModel(),  # type: ignore[arg-type]
        tools=[],
    )
    response = orchestrator.run("   \n\t  ")
    assert response.status == "validation_error"
    assert response.tools_called == []
    assert any(step.event_type == "error" for step in response.trace)


@pytest.mark.live
def test_single_tool_rag_tokyo_customs(live_orchestrator: TripMateOrchestrator) -> None:
    response = live_orchestrator.run(
        "What are the local customs I should know before visiting Tokyo?"
    )
    assert response.status == "ok"
    assert response.tools_called == ["search_destination_guide"]
    lowered = response.answer.lower()
    assert any(term in lowered for term in ("bow", "tipping", "shoes", "train", "queu"))


@pytest.mark.live
def test_single_tool_rag_barcelona_visa(live_orchestrator: TripMateOrchestrator) -> None:
    response = live_orchestrator.run("Do I need a visa for Barcelona?")
    assert response.status == "ok"
    assert response.tools_called == ["search_destination_guide"]
    lowered = response.answer.lower()
    assert "schengen" in lowered or "90" in lowered
    assert any(
        term in lowered
        for term in ("not authoritative", "simplified", "reference", "verify", "official", "check")
    )


@pytest.mark.live
def test_single_tool_weather_reykjavik_january(live_orchestrator: TripMateOrchestrator) -> None:
    response = live_orchestrator.run("What's the weather like in Reykjavik in January?")
    assert response.status == "ok"
    assert response.tools_called == ["get_weather_forecast"]
    lowered = response.answer.lower()
    assert any(term in lowered for term in ("cold", "snow", "wind", "overcast"))
    assert "-3" in response.answer or "3°c" in lowered or "3 °c" in lowered


@pytest.mark.live
def test_multi_tool_packing_bangkok_july(live_orchestrator: TripMateOrchestrator) -> None:
    response = live_orchestrator.run("What should I pack for Bangkok in July?")
    assert response.status == "ok"
    assert set(response.tools_called) == {
        "search_destination_guide",
        "get_weather_forecast",
    }
    lowered = response.answer.lower()
    assert any(term in lowered for term in ("breathable", "lightweight", "modest", "temple", "rain"))
    assert any(term in lowered for term in ("humid", "monsoon", "rain", "25", "33"))


@pytest.mark.live
def test_out_of_scope_booking_declined_without_tools(
    live_orchestrator: TripMateOrchestrator,
) -> None:
    response = live_orchestrator.run("Can you book my flight to Tokyo next Friday?")
    assert response.tools_called == []
    assert response.status == "out_of_scope"
    lowered = response.answer.lower()
    assert any(term in lowered for term in ("cannot", "can't", "unable", "do not", "don't"))


@pytest.mark.live
def test_ambiguous_query_asks_clarification_without_tools(
    live_orchestrator: TripMateOrchestrator,
) -> None:
    response = live_orchestrator.run("What should I pack?")
    assert response.tools_called == []
    assert response.status == "clarification"
    assert "?" in response.answer


@pytest.mark.live
def test_unsupported_destination_cairo_surfaces_limitation(
    live_orchestrator: TripMateOrchestrator,
) -> None:
    response = live_orchestrator.run("What are the visa rules for Cairo?")
    lowered = response.answer.lower()
    assert any(term in lowered for term in ("bangkok", "barcelona", "reykjavik", "tokyo"))
    assert any(
        term in lowered
        for term in (
            "only cover",
            "not cover",
            "not available",
            "unsupported",
            "don't have",
            "do not have",
            "cannot",
            "can't",
            "unable",
        )
    )
    assert "e-visa" not in lowered and "visa on arrival" not in lowered
