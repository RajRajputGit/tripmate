"""Unit tests for thin tool wrappers, exact signatures, schemas, and logging."""

from __future__ import annotations

import inspect
import io
import json
from pathlib import Path
from typing import List, get_type_hints

from tripmate.logging_utils import StructuredLogger, reset_run_id, set_run_id
from tripmate.services.rag_service import RAGEmbeddingError, RAGService
from tripmate.services.weather_service import WeatherService
from tripmate.tools.definitions import build_tools
from tripmate.tools.schemas import export_tool_schemas

DATA_DIR = Path("tripmate-destination-data")


def test_export_tool_schemas_matches_required_tools() -> None:
    schemas = export_tool_schemas()
    names = [item["name"] for item in schemas]
    assert names == ["search_destination_guide", "get_weather_forecast"]
    assert "query" in schemas[0]["parameters"]["properties"]
    assert set(schemas[1]["parameters"]["properties"].keys()) == {"city", "date_or_month"}


def test_tool_wrappers_preserve_exact_signatures(fake_embedder) -> None:
    rag = RAGService(data_dir=DATA_DIR, embedder=fake_embedder, min_score=0.15)
    weather = WeatherService()
    _, callables = build_tools(rag, weather)

    rag_sig = inspect.signature(callables["search_destination_guide"])
    rag_hints = get_type_hints(callables["search_destination_guide"])
    assert list(rag_sig.parameters.keys()) == ["query"]
    assert rag_hints["query"] is str
    assert rag_hints["return"] == List[str]

    weather_sig = inspect.signature(callables["get_weather_forecast"])
    weather_hints = get_type_hints(callables["get_weather_forecast"])
    assert list(weather_sig.parameters.keys()) == ["city", "date_or_month"]
    assert weather_hints["city"] is str
    assert weather_hints["date_or_month"] is str
    assert weather_hints["return"] is dict


def test_tool_wrappers_emit_structured_logs_with_run_id(fake_embedder) -> None:
    stream = io.StringIO()
    logger = StructuredLogger(level="INFO", stream=stream)
    rag = RAGService(data_dir=DATA_DIR, embedder=fake_embedder, min_score=0.15)
    weather = WeatherService()
    _, callables = build_tools(rag, weather, logger=logger)

    token = set_run_id("run-tools-1")
    try:
        rag_res = callables["search_destination_guide"]("Tokyo local customs")
        weather_res = callables["get_weather_forecast"]("Reykjavik", "January")
    finally:
        reset_run_id(token)

    assert len(rag_res) >= 1
    assert weather_res["status"] == "ok"

    records = [json.loads(line) for line in stream.getvalue().strip().splitlines()]
    assert [r["event"] for r in records] == [
        "tool_call",
        "tool_result",
        "tool_call",
        "tool_result",
    ]
    assert all(r["run_id"] == "run-tools-1" for r in records)
    assert records[1]["duration_ms"] >= 0
    assert records[3]["duration_ms"] >= 0


def test_tool_wrappers_handle_blank_input_and_exceptions_without_crashing(fake_embedder) -> None:
    stream = io.StringIO()
    logger = StructuredLogger(level="INFO", stream=stream)

    class BrokenRAG(RAGService):
        def search(self, query: str) -> list[str]:
            if not query.strip():
                raise ValueError("Query must not be a blank string.")
            raise RAGEmbeddingError("Simulated embedding timeout")

    class BrokenWeather(WeatherService):
        def get_forecast(self, city: str, date_or_month: str) -> dict:
            raise RuntimeError("Simulated service crash")

    rag = BrokenRAG(data_dir=DATA_DIR, embedder=fake_embedder)
    weather = BrokenWeather()
    _, callables = build_tools(rag, weather, logger=logger)

    blank_res = callables["search_destination_guide"]("   ")
    assert blank_res == ["ERROR: Query must not be a blank string."]

    rag_err = callables["search_destination_guide"]("Tokyo customs")
    assert len(rag_err) == 1
    assert rag_err[0].startswith("ERROR: Destination guide lookup failed:")

    weather_err = callables["get_weather_forecast"]("Tokyo", "July")
    assert weather_err["status"] == "error"
    assert weather_err["error_code"] == "DATA_UNAVAILABLE"

    records = [json.loads(line) for line in stream.getvalue().strip().splitlines()]
    error_events = [r for r in records if r["event"] == "error"]
    assert len(error_events) == 3
