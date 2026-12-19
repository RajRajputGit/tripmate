"""Unit tests for the deterministic 4x12 seasonal weather lookup service."""

from __future__ import annotations

import calendar

import pytest

from tripmate.services.weather_service import (
    SUPPORTED_CITIES,
    WEATHER_DATA,
    WeatherService,
)

ALL_MONTHS = [calendar.month_name[i] for i in range(1, 13)]


@pytest.mark.parametrize("city", SUPPORTED_CITIES)
@pytest.mark.parametrize("month", ALL_MONTHS)
def test_all_48_city_month_combinations_return_valid_schema(city: str, month: str) -> None:
    service = WeatherService()
    result = service.get_forecast(city, month)
    assert result["status"] == "ok"
    assert result["city"] == city
    assert result["period"] == month
    assert isinstance(result["conditions"], str) and result["conditions"]
    temps = result["temp_range_c"]
    assert isinstance(temps, list) and len(temps) == 2
    assert temps[0] <= temps[1]
    assert result["source"] == "mock_seasonal_table"
    assert "seasonal average" in result["notes"].lower()


@pytest.mark.parametrize(
    ("raw_city", "expected_city"),
    [
        ("tokyo", "Tokyo"),
        ("Tokyo, Japan", "Tokyo"),
        ("  BARCELONA ", "Barcelona"),
        ("bangkok thailand", "Bangkok"),
        ("Reykjavik, Iceland", "Reykjavik"),
    ],
)
def test_city_normalization(raw_city: str, expected_city: str) -> None:
    service = WeatherService()
    result = service.get_forecast(raw_city, "January")
    assert result["status"] == "ok"
    assert result["city"] == expected_city


@pytest.mark.parametrize(
    ("raw_period", "expected_month"),
    [
        ("January", "January"),
        ("jan", "January"),
        ("JAN", "January"),
        ("Sept", "September"),
        ("7", "July"),
        ("07", "July"),
        ("2026-07-15", "July"),
        ("2026/12/01", "December"),
        ("July 15", "July"),
        ("15 July", "July"),
        ("Jul 15, 2026", "July"),
    ],
)
def test_period_normalization(raw_period: str, expected_month: str) -> None:
    service = WeatherService()
    result = service.get_forecast("Tokyo", raw_period)
    assert result["status"] == "ok"
    assert result["period"] == expected_month


def test_unknown_city_returns_unsupported_city_error() -> None:
    service = WeatherService()
    result = service.get_forecast("Cairo", "January")
    assert result["status"] == "error"
    assert result["error_code"] == "UNSUPPORTED_CITY"
    assert "Bangkok, Barcelona, Reykjavik, Tokyo" in result["message"]


@pytest.mark.parametrize(
    ("city", "period", "expected_code"),
    [
        ("", "January", "INVALID_INPUT"),
        ("   ", "January", "INVALID_INPUT"),
        ("Tokyo", "", "INVALID_INPUT"),
        ("Tokyo", "   ", "INVALID_INPUT"),
        ("Tokyo", "sometime soon", "INVALID_PERIOD"),
        ("Tokyo", "Marsday", "INVALID_PERIOD"),
        ("Tokyo", "2026-13-01", "INVALID_PERIOD"),
        ("Tokyo", "February 30", "INVALID_PERIOD"),
    ],
)
def test_invalid_inputs_and_periods_return_explicit_errors(
    city: str,
    period: str,
    expected_code: str,
) -> None:
    service = WeatherService()
    result = service.get_forecast(city, period)
    assert result["status"] == "error"
    assert result["error_code"] == expected_code


def test_missing_or_corrupted_table_entry_returns_data_unavailable() -> None:
    broken_table = {
        "Tokyo": {
            "January": {"conditions": "Invalid temps", "temp_range_c": [20, 5]},
        }
    }
    service = WeatherService(table=broken_table)

    corrupted = service.get_forecast("Tokyo", "January")
    assert corrupted["status"] == "error"
    assert corrupted["error_code"] == "DATA_UNAVAILABLE"

    missing = service.get_forecast("Tokyo", "February")
    assert missing["status"] == "error"
    assert missing["error_code"] == "DATA_UNAVAILABLE"

    # Confirm default WEATHER_DATA has all 4 cities and 12 months.
    assert set(WEATHER_DATA.keys()) == set(SUPPORTED_CITIES)
