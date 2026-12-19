"""Canonical tool descriptions and Pydantic argument schemas exposed to the LLM."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

SEARCH_DESTINATION_GUIDE_NAME = "search_destination_guide"
SEARCH_DESTINATION_GUIDE_DESCRIPTION = (
    "Search TripMate's destination knowledge base for non-authoritative reference "
    "guidance on supported cities: Bangkok (Thailand), Barcelona (Spain), "
    "Reykjavik (Iceland), and Tokyo (Japan). Covers 5 topics: visa & entry, "
    "best time to visit, local customs, packing tips, and safety & health. "
    "Use for destination knowledge and packing guidance, NOT for weather forecasts."
)

GET_WEATHER_FORECAST_NAME = "get_weather_forecast"
GET_WEATHER_FORECAST_DESCRIPTION = (
    "Get typical seasonal weather conditions and Celsius temperature range "
    "(temp_range_c) for a supported destination (Bangkok, Barcelona, Reykjavik, Tokyo) "
    "and a travel month or date (e.g., 'January', 'Jul', '07', '2026-07-15', 'July 15'). "
    "Use for weather, climate, or temperature questions, and combine with "
    "search_destination_guide when answering packing advice queries."
)


class SearchDestinationGuideInput(BaseModel):
    """Input schema for search_destination_guide."""

    query: str = Field(
        ...,
        description=(
            "Natural-language topic or question including the city name when known "
            "(e.g., 'Tokyo local customs' or 'Reykjavik packing tips')."
        ),
    )


class GetWeatherForecastInput(BaseModel):
    """Input schema for get_weather_forecast."""

    city: str = Field(
        ...,
        description="Destination city name (e.g., 'Bangkok', 'Barcelona', 'Reykjavik', 'Tokyo').",
    )
    date_or_month: str = Field(
        ...,
        description=(
            "Travel month name, abbreviation, month number, or date "
            "(e.g., 'July', 'jan', '07', '2026-07-15', or 'July 15')."
        ),
    )


def export_tool_schemas() -> list[dict[str, Any]]:
    """Return canonical tool names, descriptions, and JSON parameter schemas."""
    return [
        {
            "name": SEARCH_DESTINATION_GUIDE_NAME,
            "description": SEARCH_DESTINATION_GUIDE_DESCRIPTION,
            "parameters": SearchDestinationGuideInput.model_json_schema(),
        },
        {
            "name": GET_WEATHER_FORECAST_NAME,
            "description": GET_WEATHER_FORECAST_DESCRIPTION,
            "parameters": GetWeatherForecastInput.model_json_schema(),
        },
    ]
