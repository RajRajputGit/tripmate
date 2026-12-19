"""Deterministic 4-city x 12-month seasonal weather lookup service (Option B)."""

from __future__ import annotations

import calendar
import re
from datetime import date
from typing import Any, Mapping

from tripmate.models import WeatherError, WeatherSuccess

SUPPORTED_CITIES: tuple[str, ...] = ("Bangkok", "Barcelona", "Reykjavik", "Tokyo")

_CITY_ALIASES: dict[str, str] = {
    "bangkok": "Bangkok",
    "bangkok thailand": "Bangkok",
    "barcelona": "Barcelona",
    "barcelona spain": "Barcelona",
    "reykjavik": "Reykjavik",
    "reykjavik iceland": "Reykjavik",
    "tokyo": "Tokyo",
    "tokyo japan": "Tokyo",
}

_MONTH_NAMES: tuple[str, ...] = tuple(calendar.month_name[i] for i in range(1, 13))

_MONTH_ALIASES: dict[str, str] = {}
for _idx in range(1, 13):
    _full = calendar.month_name[_idx]
    _abbr = calendar.month_abbr[_idx]
    _MONTH_ALIASES[_full.lower()] = _full
    _MONTH_ALIASES[_abbr.lower()] = _full
    _MONTH_ALIASES[str(_idx)] = _full
    _MONTH_ALIASES[f"{_idx:02d}"] = _full
_MONTH_ALIASES["sept"] = "September"

_MAX_DAYS_BY_MONTH: dict[str, int] = {
    "January": 31,
    "February": 29,
    "March": 31,
    "April": 30,
    "May": 31,
    "June": 30,
    "July": 31,
    "August": 31,
    "September": 30,
    "October": 31,
    "November": 30,
    "December": 31,
}

WEATHER_NOTES = "Typical seasonal average; check live forecasts closer to travel."

# Deterministic 4-city x 12-month seasonal estimates aligned with guide climate notes.
WEATHER_DATA: dict[str, dict[str, dict[str, Any]]] = {
    "Bangkok": {
        "January": {"conditions": "Warm, dry, and sunny with comfortable humidity", "temp_range_c": [21, 32]},
        "February": {"conditions": "Warm, dry, and mostly sunny with rising heat", "temp_range_c": [23, 33]},
        "March": {"conditions": "Hot and sunny with increasing humidity", "temp_range_c": [25, 34]},
        "April": {"conditions": "Very hot and humid; peak hot season", "temp_range_c": [26, 36]},
        "May": {"conditions": "Hot and humid with early monsoon showers", "temp_range_c": [26, 35]},
        "June": {"conditions": "Warm, humid, and rainy with short heavy monsoon bursts", "temp_range_c": [25, 33]},
        "July": {"conditions": "Hot, humid, and rainy with frequent afternoon monsoon showers", "temp_range_c": [25, 33]},
        "August": {"conditions": "Warm, very humid, and rainy with frequent monsoon downpours", "temp_range_c": [25, 33]},
        "September": {"conditions": "Warm, humid, and peak rainy season with heavy bursts", "temp_range_c": [24, 32]},
        "October": {"conditions": "Warm and humid with tapering monsoon showers", "temp_range_c": [24, 32]},
        "November": {"conditions": "Warm, pleasant, and drying out as cool season begins", "temp_range_c": [23, 32]},
        "December": {"conditions": "Warm, dry, and comfortable with lower humidity", "temp_range_c": [21, 31]},
    },
    "Barcelona": {
        "January": {"conditions": "Mild winter days, cool evenings, and occasional rain", "temp_range_c": [6, 14]},
        "February": {"conditions": "Mild and crisp with occasional coastal showers", "temp_range_c": [7, 15]},
        "March": {"conditions": "Mild spring weather with increasing sunshine", "temp_range_c": [9, 17]},
        "April": {"conditions": "Pleasant and mild with occasional light spring showers", "temp_range_c": [11, 19]},
        "May": {"conditions": "Warm, pleasant, and mostly sunny", "temp_range_c": [14, 22]},
        "June": {"conditions": "Warm to hot and sunny with low rainfall", "temp_range_c": [18, 26]},
        "July": {"conditions": "Hot, sunny, and dry coastal summer weather", "temp_range_c": [21, 29]},
        "August": {"conditions": "Hot, sunny, and humid with rare brief showers", "temp_range_c": [21, 29]},
        "September": {"conditions": "Warm and pleasant with occasional autumn showers", "temp_range_c": [18, 26]},
        "October": {"conditions": "Mild to warm with moderate autumn rain risk", "temp_range_c": [14, 22]},
        "November": {"conditions": "Cool to mild with crisp evenings and occasional rain", "temp_range_c": [10, 17]},
        "December": {"conditions": "Mild coastal winter with cool nights and occasional showers", "temp_range_c": [7, 14]},
    },
    "Reykjavik": {
        "January": {"conditions": "Cold, overcast, short daylight, occasional snow and strong winds", "temp_range_c": [-3, 3]},
        "February": {"conditions": "Cold, windy, and changeable with snow or sleet showers", "temp_range_c": [-2, 3]},
        "March": {"conditions": "Cold to cool, brisk winds, and mixed snow or rain", "temp_range_c": [-1, 4]},
        "April": {"conditions": "Cool and changeable with lengthening daylight and brisk winds", "temp_range_c": [1, 6]},
        "May": {"conditions": "Cool, bright, and breezy with occasional light rain", "temp_range_c": [4, 9]},
        "June": {"conditions": "Mild with near-midnight sun and changeable coastal skies", "temp_range_c": [7, 12]},
        "July": {"conditions": "Mild and bright with light occasional rain and cool breezes", "temp_range_c": [9, 14]},
        "August": {"conditions": "Mild, breezy, and changeable with occasional rain showers", "temp_range_c": [8, 13]},
        "September": {"conditions": "Cool, windy, and unsettled with frequent rain", "temp_range_c": [5, 10]},
        "October": {"conditions": "Cold to cool, windy, and wet with early frost risk", "temp_range_c": [2, 7]},
        "November": {"conditions": "Cold, windy, and dark with rain or early snow", "temp_range_c": [-1, 4]},
        "December": {"conditions": "Cold, very short daylight, strong winds, and snow or sleet", "temp_range_c": [-3, 2]},
    },
    "Tokyo": {
        "January": {"conditions": "Cool, crisp, and mostly dry with clear winter skies", "temp_range_c": [2, 10]},
        "February": {"conditions": "Cool and dry with occasional chilly winds or light snow", "temp_range_c": [2, 11]},
        "March": {"conditions": "Mild and changeable as spring begins", "temp_range_c": [5, 14]},
        "April": {"conditions": "Mild and pleasant for spring blossoms with occasional showers", "temp_range_c": [10, 19]},
        "May": {"conditions": "Mild to warm and comfortable with light occasional rain", "temp_range_c": [15, 23]},
        "June": {"conditions": "Warm, humid, and rainy during Japan's June rainy season", "temp_range_c": [18, 25]},
        "July": {"conditions": "Hot, humid, and muggy with occasional summer showers", "temp_range_c": [22, 30]},
        "August": {"conditions": "Hot and very humid with possible late-summer typhoon rain", "temp_range_c": [23, 31]},
        "September": {"conditions": "Warm and humid with typhoon-season heavy rain risk", "temp_range_c": [20, 27]},
        "October": {"conditions": "Mild and pleasant with occasional autumn or late-typhoon rain", "temp_range_c": [14, 22]},
        "November": {"conditions": "Crisp, mild, and mostly dry with clear autumn days", "temp_range_c": [9, 17]},
        "December": {"conditions": "Cool, dry, and sunny with chilly evenings", "temp_range_c": [4, 12]},
    },
}


def normalize_city(raw_city: str) -> str | None:
    """Normalize a city string (case-insensitive, optional country suffix) to canonical form."""
    if not isinstance(raw_city, str):
        return None
    cleaned = re.sub(r"[,/]+", " ", raw_city).strip()
    cleaned = re.sub(r"\s+", " ", cleaned).lower()
    if not cleaned:
        return None
    if cleaned in _CITY_ALIASES:
        return _CITY_ALIASES[cleaned]
    first_word = cleaned.split(" ", maxsplit=1)[0]
    return _CITY_ALIASES.get(first_word)


def normalize_period(raw_period: str) -> str | None:
    """Normalize a month name, abbreviation, month number, or date string to full month."""
    if not isinstance(raw_period, str):
        return None
    cleaned = raw_period.strip()
    if not cleaned:
        return None

    low = cleaned.lower().rstrip(".")
    if low in _MONTH_ALIASES:
        return _MONTH_ALIASES[low]

    # ISO format: YYYY-MM-DD or YYYY/MM/DD
    iso_match = re.fullmatch(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", cleaned)
    if iso_match:
        year, month, day = (int(part) for part in iso_match.groups())
        try:
            parsed = date(year, month, day)
        except ValueError:
            return None
        return _MONTH_NAMES[parsed.month - 1]

    # Year-month: YYYY-MM
    ym_match = re.fullmatch(r"(\d{4})[-/](\d{1,2})", cleaned)
    if ym_match:
        _, month = (int(part) for part in ym_match.groups())
        if 1 <= month <= 12:
            return _MONTH_NAMES[month - 1]
        return None

    # "July 15", "Jul 15", "July 15, 2026"
    md_match = re.fullmatch(r"([a-zA-Z]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,\s*\d{4})?", cleaned)
    if md_match:
        month_token, day_str = md_match.groups()
        month_name = _MONTH_ALIASES.get(month_token.lower())
        day = int(day_str)
        if month_name and 1 <= day <= _MAX_DAYS_BY_MONTH[month_name]:
            return month_name
        return None

    # "15 July", "15th Jul 2026"
    dm_match = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)?\s+([a-zA-Z]+)\.?(?:,?\s*\d{4})?", cleaned)
    if dm_match:
        day_str, month_token = dm_match.groups()
        month_name = _MONTH_ALIASES.get(month_token.lower())
        day = int(day_str)
        if month_name and 1 <= day <= _MAX_DAYS_BY_MONTH[month_name]:
            return month_name
        return None

    return None


class WeatherService:
    """Provides deterministic seasonal weather forecasts for supported TripMate cities."""

    def __init__(self, table: Mapping[str, Mapping[str, dict[str, Any]]] | None = None) -> None:
        self._table = table if table is not None else WEATHER_DATA

    def get_forecast(self, city: str, date_or_month: str) -> WeatherSuccess | WeatherError:
        """Look up seasonal weather conditions and Celsius temperature range."""
        if not isinstance(city, str) or not city.strip():
            return WeatherError(
                status="error",
                city=str(city or "").strip(),
                period=str(date_or_month or "").strip(),
                error_code="INVALID_INPUT",
                message="City must be a non-empty string.",
            )

        if not isinstance(date_or_month, str) or not date_or_month.strip():
            return WeatherError(
                status="error",
                city=city.strip(),
                period=str(date_or_month or "").strip(),
                error_code="INVALID_INPUT",
                message="Date or month must be a non-empty string.",
            )

        normalized_city = normalize_city(city)
        if normalized_city is None:
            supported = ", ".join(SUPPORTED_CITIES)
            return WeatherError(
                status="error",
                city=city.strip(),
                period=date_or_month.strip(),
                error_code="UNSUPPORTED_CITY",
                message=(
                    f"Weather data is not available for {city.strip()!r}. "
                    f"Supported cities: {supported}."
                ),
            )

        normalized_period = normalize_period(date_or_month)
        if normalized_period is None:
            return WeatherError(
                status="error",
                city=normalized_city,
                period=date_or_month.strip(),
                error_code="INVALID_PERIOD",
                message=(
                    f"Could not parse date or month {date_or_month.strip()!r}. "
                    "Provide a month name (e.g., 'July'), abbreviation ('Jul'), "
                    "month number ('07'), or date ('2026-07-15')."
                ),
            )

        entry = self._table.get(normalized_city, {}).get(normalized_period)
        if not isinstance(entry, Mapping):
            return WeatherError(
                status="error",
                city=normalized_city,
                period=normalized_period,
                error_code="DATA_UNAVAILABLE",
                message=f"Weather data is unavailable for {normalized_city} in {normalized_period}.",
            )

        conditions = entry.get("conditions")
        temp_range = entry.get("temp_range_c")
        if (
            not isinstance(conditions, str)
            or not conditions.strip()
            or not isinstance(temp_range, (list, tuple))
            or len(temp_range) != 2
            or not all(isinstance(t, (int, float)) and not isinstance(t, bool) for t in temp_range)
            or temp_range[0] > temp_range[1]
        ):
            return WeatherError(
                status="error",
                city=normalized_city,
                period=normalized_period,
                error_code="DATA_UNAVAILABLE",
                message=f"Weather entry for {normalized_city} in {normalized_period} is malformed.",
            )

        return WeatherSuccess(
            status="ok",
            city=normalized_city,
            period=normalized_period,
            conditions=conditions.strip(),
            temp_range_c=[int(temp_range[0]), int(temp_range[1])],
            source="mock_seasonal_table",
            notes=WEATHER_NOTES,
        )
