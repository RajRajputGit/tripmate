"""Typed domain and response models for TripMate."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, TypedDict


@dataclass(frozen=True, slots=True)
class DestinationChunk:
    """Single parsed destination guide section chunk."""

    chunk_id: str
    city: str
    country: str
    section: str
    content: str
    source_file: str
    disclaimer: str

    def to_embedding_text(self) -> str:
        """Build self-contained text for vector embedding without the repeated disclaimer."""
        return f"City: {self.city}, {self.country}\nSection: {self.section}\n{self.content}"

    def to_attributed_text(self) -> str:
        """Format chunk with city, country, and section headers for LLM/user consumption."""
        return f"[City: {self.city}, {self.country} | Section: {self.section}]\n{self.content}"


class WeatherSuccess(TypedDict):
    """Consistent success payload returned by get_weather_forecast."""

    status: Literal["ok"]
    city: str
    period: str
    conditions: str
    temp_range_c: list[int]
    source: Literal["mock_seasonal_table"]
    notes: str


class WeatherError(TypedDict):
    """Consistent error payload returned by get_weather_forecast."""

    status: Literal["error"]
    city: str
    period: str
    error_code: Literal[
        "INVALID_INPUT",
        "UNSUPPORTED_CITY",
        "INVALID_PERIOD",
        "DATA_UNAVAILABLE",
    ]
    message: str


TraceEventType = Literal["decision", "tool_call", "tool_result", "error", "final_response"]
AgentStatus = Literal["ok", "clarification", "out_of_scope", "validation_error", "error"]


@dataclass(frozen=True, slots=True)
class TraceStep:
    """Single ordered step in an agent reasoning and execution trace."""

    step: int
    event_type: TraceEventType
    tool_name: str | None = None
    arguments: dict[str, Any] | None = None
    result_summary: Any | None = None
    rationale: str = ""
    duration_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize trace step to a plain dictionary."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AgentResponse:
    """Final structured output returned by TripMateOrchestrator.run()."""

    query: str
    answer: str
    tools_called: list[str] = field(default_factory=list)
    trace: list[TraceStep] = field(default_factory=list)
    status: AgentStatus = "ok"

    def to_dict(self) -> dict[str, Any]:
        """Serialize full response including nested trace steps."""
        return {
            "query": self.query,
            "answer": self.answer,
            "tools_called": list(self.tools_called),
            "trace": [step.to_dict() for step in self.trace],
            "status": self.status,
        }
