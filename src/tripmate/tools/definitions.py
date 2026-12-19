"""Thin, validated, logged tool wrappers around RAGService and WeatherService."""

from __future__ import annotations

import time
from typing import Any, Callable, List

from langchain_core.tools import BaseTool, StructuredTool

from tripmate.logging_utils import StructuredLogger
from tripmate.services.rag_service import RAGService
from tripmate.services.weather_service import WeatherService
from tripmate.tools.schemas import (
    GET_WEATHER_FORECAST_DESCRIPTION,
    GET_WEATHER_FORECAST_NAME,
    SEARCH_DESTINATION_GUIDE_DESCRIPTION,
    SEARCH_DESTINATION_GUIDE_NAME,
    GetWeatherForecastInput,
    SearchDestinationGuideInput,
)


def build_tools(
    rag_service: RAGService,
    weather_service: WeatherService,
    logger: StructuredLogger | None = None,
) -> tuple[list[BaseTool], dict[str, Callable[..., Any]]]:
    """Create LangGraph tools and raw callable map preserving exact required signatures."""
    active_logger = logger or StructuredLogger()

    def search_destination_guide(query: str) -> List[str]:
        """Retrieve relevant destination guide passages from the 4-city knowledge base."""
        start = time.perf_counter()
        args = {"query": query}
        active_logger.log_event(
            event="tool_call",
            tool_name=SEARCH_DESTINATION_GUIDE_NAME,
            arguments=args,
            status="started",
        )
        try:
            results = rag_service.search(query)
        except ValueError as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            active_logger.log_event(
                event="error",
                level="WARNING",
                tool_name=SEARCH_DESTINATION_GUIDE_NAME,
                arguments=args,
                status="validation_error",
                duration_ms=duration_ms,
                detail=str(exc),
            )
            return [f"ERROR: {exc}"]
        except Exception as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            active_logger.log_event(
                event="error",
                level="ERROR",
                tool_name=SEARCH_DESTINATION_GUIDE_NAME,
                arguments=args,
                status="error",
                duration_ms=duration_ms,
                detail=f"{type(exc).__name__}: {exc}",
            )
            return [f"ERROR: Destination guide lookup failed: {exc}"]

        duration_ms = (time.perf_counter() - start) * 1000.0
        active_logger.log_event(
            event="tool_result",
            tool_name=SEARCH_DESTINATION_GUIDE_NAME,
            arguments=args,
            status="ok",
            duration_ms=duration_ms,
            detail=f"Returned {len(results)} chunk(s).",
        )
        return results

    def get_weather_forecast(city: str, date_or_month: str) -> dict:
        """Retrieve typical seasonal weather conditions and Celsius range for a city/period."""
        start = time.perf_counter()
        args = {"city": city, "date_or_month": date_or_month}
        active_logger.log_event(
            event="tool_call",
            tool_name=GET_WEATHER_FORECAST_NAME,
            arguments=args,
            status="started",
        )
        try:
            result = dict(weather_service.get_forecast(city, date_or_month))
        except Exception as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            active_logger.log_event(
                event="error",
                level="ERROR",
                tool_name=GET_WEATHER_FORECAST_NAME,
                arguments=args,
                status="error",
                duration_ms=duration_ms,
                detail=f"{type(exc).__name__}: {exc}",
            )
            return {
                "status": "error",
                "city": str(city or "").strip(),
                "period": str(date_or_month or "").strip(),
                "error_code": "DATA_UNAVAILABLE",
                "message": f"Weather lookup failed: {exc}",
            }

        duration_ms = (time.perf_counter() - start) * 1000.0
        result_status = str(result.get("status", "ok"))
        active_logger.log_event(
            event="tool_result" if result_status == "ok" else "error",
            level="INFO" if result_status == "ok" else "WARNING",
            tool_name=GET_WEATHER_FORECAST_NAME,
            arguments=args,
            status=result_status,
            duration_ms=duration_ms,
            detail=result.get("message") or result.get("conditions") or "",
        )
        return result

    rag_tool = StructuredTool.from_function(
        func=search_destination_guide,
        name=SEARCH_DESTINATION_GUIDE_NAME,
        description=SEARCH_DESTINATION_GUIDE_DESCRIPTION,
        args_schema=SearchDestinationGuideInput,
    )
    weather_tool = StructuredTool.from_function(
        func=get_weather_forecast,
        name=GET_WEATHER_FORECAST_NAME,
        description=GET_WEATHER_FORECAST_DESCRIPTION,
        args_schema=GetWeatherForecastInput,
    )

    tools: list[BaseTool] = [rag_tool, weather_tool]
    raw_callables: dict[str, Callable[..., Any]] = {
        SEARCH_DESTINATION_GUIDE_NAME: search_destination_guide,
        GET_WEATHER_FORECAST_NAME: get_weather_forecast,
    }
    return tools, raw_callables
