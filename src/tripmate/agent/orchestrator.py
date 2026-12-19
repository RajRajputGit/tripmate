"""LangGraph single-agent orchestrator with bounded tool loop and structured tracing."""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Annotated, Any, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from tripmate.agent.prompts import SYSTEM_PROMPT
from tripmate.config import Settings, get_configured_secrets, load_settings, validate_live_credentials
from tripmate.logging_utils import StructuredLogger, reset_run_id, set_run_id
from tripmate.models import AgentResponse, AgentStatus, TraceStep
from tripmate.services.rag_service import RAGService, build_embedder
from tripmate.services.weather_service import WeatherService
from tripmate.tools.definitions import build_tools

_STATUS_TAG_RE = re.compile(r"^\s*\[(OUT_OF_SCOPE|CLARIFICATION)\]\s*", re.IGNORECASE)
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]+")


class AgentState(TypedDict):
    """State passed across LangGraph nodes during a single query run."""

    messages: Annotated[list[BaseMessage], add_messages]
    iterations: int
    trace_steps: list[TraceStep]
    tools_called: list[str]
    loop_limit_hit: bool


def _extract_text_content(content: Any) -> str:
    """Normalize LangChain AIMessage.content (str or structured block list) to plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                if item.strip():
                    parts.append(item.strip())
            elif isinstance(item, dict) and item.get("type") == "text":
                text = str(item.get("text") or "").strip()
                if text:
                    parts.append(text)
        return "\n".join(parts).strip()
    return str(content or "").strip()


def _summarize_tool_output(output: Any, max_len: int = 240) -> Any:
    """Keep trace summaries readable while preserving structured error dicts."""
    if isinstance(output, dict):
        return output
    if isinstance(output, list):
        if not output:
            return []
        return [
            item if len(str(item)) <= max_len else str(item)[:max_len] + "..."
            for item in output
        ]
    text = str(output)
    return text if len(text) <= max_len else text[:max_len] + "..."


def _classify_and_clean_answer(raw_answer: str, tools_called: list[str], loop_limit_hit: bool) -> tuple[str, AgentStatus]:
    """Strip optional status tag and determine AgentStatus without keyword routing."""
    if loop_limit_hit:
        return raw_answer, "error"

    match = _STATUS_TAG_RE.match(raw_answer)
    if match:
        tag = match.group(1).upper()
        cleaned = raw_answer[match.end() :].strip()
        if not tools_called:
            status: AgentStatus = "out_of_scope" if tag == "OUT_OF_SCOPE" else "clarification"
            return cleaned, status
        return cleaned, "ok"

    return raw_answer.strip(), "ok"


def build_chat_model(settings: Settings) -> BaseChatModel:
    """Construct the configured LangGraph chat model with timeout settings."""
    if settings.llm_provider != "google_genai":
        raise ValueError(
            f"Unsupported LLM_PROVIDER {settings.llm_provider!r}. Expected 'google_genai'."
        )
    if not settings.llm_api_key:
        raise ValueError("Missing GOOGLE_API_KEY / LLM_API_KEY for chat LLM.")

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        request_timeout=settings.timeout_seconds,
    )


class TripMateOrchestrator:
    """LangGraph single-agent orchestrator for dynamic travel planning queries."""

    def __init__(
        self,
        *,
        settings: Settings,
        chat_model: BaseChatModel,
        tools: list[BaseTool],
        logger: StructuredLogger | None = None,
    ) -> None:
        self._settings = settings
        self._tools = list(tools)
        self._tool_map: dict[str, BaseTool] = {tool.name: tool for tool in tools}
        self._model_with_tools = chat_model.bind_tools(self._tools)
        self._logger = logger or StructuredLogger(
            level=settings.log_level,
            extra_secrets=get_configured_secrets(settings),
        )
        self._graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("agent", self._agent_node)
        graph.add_node("tools", self._tools_node)
        graph.add_node("limit_fallback", self._limit_fallback_node)

        graph.add_edge(START, "agent")
        graph.add_conditional_edges(
            "agent",
            self._route_after_agent,
            {
                "tools": "tools",
                "limit_fallback": "limit_fallback",
                "end": END,
            },
        )
        graph.add_edge("tools", "agent")
        graph.add_edge("limit_fallback", END)
        return graph.compile()

    def _agent_node(self, state: AgentState) -> dict[str, Any]:
        start = time.perf_counter()
        prompt_messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        response: AIMessage = self._model_with_tools.invoke(prompt_messages)
        duration_ms = (time.perf_counter() - start) * 1000.0

        tool_calls = list(getattr(response, "tool_calls", None) or [])
        text_content = _extract_text_content(response.content)
        trace_steps = list(state["trace_steps"])
        next_step = len(trace_steps) + 1

        if tool_calls:
            selected_names = [str(tc.get("name", "")) for tc in tool_calls]
            rationale = text_content or f"Model selected tool(s): {', '.join(selected_names)}"
            summary: Any = [
                {"tool": tc.get("name"), "arguments": tc.get("args", {})}
                for tc in tool_calls
            ]
        else:
            rationale = "Model decided no tool call was needed and generated a direct response."
            summary = "direct_response"

        trace_steps.append(
            TraceStep(
                step=next_step,
                event_type="decision",
                tool_name=None,
                arguments=None,
                result_summary=summary,
                rationale=rationale,
                duration_ms=round(duration_ms, 2),
            )
        )
        self._logger.log_event(
            event="agent_decision",
            tool_name=", ".join(str(tc.get("name", "")) for tc in tool_calls) or None,
            arguments={"tool_calls": [tc.get("args", {}) for tc in tool_calls]} if tool_calls else None,
            status="ok",
            duration_ms=duration_ms,
            detail=rationale,
        )
        return {
            "messages": [response],
            "iterations": state["iterations"] + 1,
            "trace_steps": trace_steps,
        }

    def _route_after_agent(self, state: AgentState) -> str:
        last_message = state["messages"][-1]
        tool_calls = list(getattr(last_message, "tool_calls", None) or [])
        if not tool_calls:
            return "end"
        if state["iterations"] > self._settings.max_tool_iterations:
            return "limit_fallback"
        return "tools"

    def _tools_node(self, state: AgentState) -> dict[str, Any]:
        last_message = state["messages"][-1]
        tool_calls = list(getattr(last_message, "tool_calls", None) or [])
        trace_steps = list(state["trace_steps"])
        tools_called = list(state["tools_called"])
        tool_messages: list[ToolMessage] = []

        for tc in tool_calls:
            tool_name = str(tc.get("name") or "")
            raw_args = tc.get("args")
            tool_call_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}")

            if not isinstance(raw_args, dict):
                msg = f"Malformed arguments for tool {tool_name!r}: expected object, got {type(raw_args).__name__}."
                self._logger.log_event(
                    event="error",
                    level="WARNING",
                    tool_name=tool_name or None,
                    status="invalid_tool_args",
                    detail=msg,
                )
                trace_steps.append(
                    TraceStep(
                        step=len(trace_steps) + 1,
                        event_type="error",
                        tool_name=tool_name or None,
                        arguments=None,
                        result_summary={"error": msg},
                        rationale="Rejected malformed tool arguments from LLM.",
                        duration_ms=0.0,
                    )
                )
                tool_messages.append(
                    ToolMessage(
                        content=json.dumps({"status": "error", "message": msg}),
                        tool_call_id=tool_call_id,
                        name=tool_name or "unknown_tool",
                    )
                )
                continue

            trace_steps.append(
                TraceStep(
                    step=len(trace_steps) + 1,
                    event_type="tool_call",
                    tool_name=tool_name,
                    arguments=dict(raw_args),
                    result_summary=None,
                    rationale=f"Executing requested tool '{tool_name}'.",
                    duration_ms=None,
                )
            )

            tool = self._tool_map.get(tool_name)
            if tool is None:
                msg = f"Unknown tool requested by model: {tool_name!r}."
                self._logger.log_event(
                    event="error",
                    level="WARNING",
                    tool_name=tool_name,
                    arguments=raw_args,
                    status="unknown_tool",
                    detail=msg,
                )
                trace_steps.append(
                    TraceStep(
                        step=len(trace_steps) + 1,
                        event_type="error",
                        tool_name=tool_name,
                        arguments=dict(raw_args),
                        result_summary={"error": msg},
                        rationale="Model requested an unregistered tool name.",
                        duration_ms=0.0,
                    )
                )
                tool_messages.append(
                    ToolMessage(
                        content=json.dumps({"status": "error", "message": msg}),
                        tool_call_id=tool_call_id,
                        name=tool_name,
                    )
                )
                continue

            start = time.perf_counter()
            try:
                output = tool.invoke(raw_args)
                duration_ms = (time.perf_counter() - start) * 1000.0
                tools_called.append(tool_name)
                trace_steps.append(
                    TraceStep(
                        step=len(trace_steps) + 1,
                        event_type="tool_result",
                        tool_name=tool_name,
                        arguments=dict(raw_args),
                        result_summary=_summarize_tool_output(output),
                        rationale=f"Tool '{tool_name}' completed.",
                        duration_ms=round(duration_ms, 2),
                    )
                )
                serialized = (
                    json.dumps(output, ensure_ascii=False)
                    if isinstance(output, (dict, list))
                    else str(output)
                )
                tool_messages.append(
                    ToolMessage(
                        content=serialized,
                        tool_call_id=tool_call_id,
                        name=tool_name,
                    )
                )
            except Exception as exc:
                duration_ms = (time.perf_counter() - start) * 1000.0
                err_msg = f"Tool '{tool_name}' execution failed: {exc}"
                self._logger.log_event(
                    event="error",
                    level="ERROR",
                    tool_name=tool_name,
                    arguments=raw_args,
                    status="tool_error",
                    duration_ms=duration_ms,
                    detail=err_msg,
                )
                trace_steps.append(
                    TraceStep(
                        step=len(trace_steps) + 1,
                        event_type="error",
                        tool_name=tool_name,
                        arguments=dict(raw_args),
                        result_summary={"error": err_msg},
                        rationale="Tool execution raised an exception; error returned to agent.",
                        duration_ms=round(duration_ms, 2),
                    )
                )
                tool_messages.append(
                    ToolMessage(
                        content=json.dumps({"status": "error", "message": err_msg}),
                        tool_call_id=tool_call_id,
                        name=tool_name,
                    )
                )

        return {
            "messages": tool_messages,
            "trace_steps": trace_steps,
            "tools_called": tools_called,
        }

    def _limit_fallback_node(self, state: AgentState) -> dict[str, Any]:
        msg = (
            "I could not complete this request because the assistant exceeded the "
            f"maximum tool-call limit ({self._settings.max_tool_iterations}). "
            "Please try rephrasing your travel question."
        )
        self._logger.log_event(
            event="fallback",
            level="WARNING",
            status="loop_limit",
            detail=msg,
        )
        trace_steps = list(state["trace_steps"])
        trace_steps.append(
            TraceStep(
                step=len(trace_steps) + 1,
                event_type="error",
                tool_name=None,
                arguments=None,
                result_summary={"error": "max_tool_iterations_exceeded"},
                rationale=f"Stopped execution after {self._settings.max_tool_iterations} tool iteration(s).",
                duration_ms=None,
            )
        )
        return {
            "messages": [AIMessage(content=msg)],
            "trace_steps": trace_steps,
            "loop_limit_hit": True,
        }

    def run(self, query: str) -> AgentResponse:
        """Execute a single natural-language travel query through the LangGraph agent."""
        run_id = uuid.uuid4().hex[:8]
        token = set_run_id(run_id)
        run_start = time.perf_counter()
        try:
            if not isinstance(query, str) or not _CONTROL_CHAR_RE.sub("", query).strip():
                validation_msg = "Please enter a valid travel question in plain text."
                self._logger.log_event(
                    event="error",
                    level="WARNING",
                    status="validation_error",
                    detail="Rejected empty or malformed query before LLM invocation.",
                )
                trace = [
                    TraceStep(
                        step=1,
                        event_type="error",
                        rationale="Rejected empty or malformed input before calling LLM.",
                        result_summary={"status": "validation_error"},
                    )
                ]
                return AgentResponse(
                    query=query if isinstance(query, str) else "",
                    answer=validation_msg,
                    tools_called=[],
                    trace=trace,
                    status="validation_error",
                )

            cleaned_query = query.strip()
            initial_state: AgentState = {
                "messages": [HumanMessage(content=cleaned_query)],
                "iterations": 0,
                "trace_steps": [],
                "tools_called": [],
                "loop_limit_hit": False,
            }
            recursion_limit = 2 * self._settings.max_tool_iterations + 2

            try:
                final_state = self._graph.invoke(
                    initial_state,
                    config={"recursion_limit": recursion_limit},
                )
            except Exception as exc:
                duration_ms = (time.perf_counter() - run_start) * 1000.0
                err_msg = (
                    "I could not complete your request due to a model or service error. "
                    "Please check your API configuration or try again shortly."
                )
                self._logger.log_event(
                    event="error",
                    level="ERROR",
                    status="provider_error",
                    duration_ms=duration_ms,
                    detail=f"{type(exc).__name__}: {exc}",
                )
                return AgentResponse(
                    query=cleaned_query,
                    answer=err_msg,
                    tools_called=[],
                    trace=[
                        TraceStep(
                            step=1,
                            event_type="error",
                            result_summary={"error": type(exc).__name__},
                            rationale="Agent invocation failed with provider or runtime exception.",
                            duration_ms=round(duration_ms, 2),
                        )
                    ],
                    status="error",
                )

            last_msg = final_state["messages"][-1]
            raw_answer = _extract_text_content(getattr(last_msg, "content", ""))
            tools_called = list(final_state.get("tools_called", []))
            loop_limit_hit = bool(final_state.get("loop_limit_hit", False))
            answer, status = _classify_and_clean_answer(
                raw_answer,
                tools_called=tools_called,
                loop_limit_hit=loop_limit_hit,
            )

            if not answer:
                answer = "I could not generate a response for that query. Please try rephrasing."
                status = "error"

            trace_steps = list(final_state.get("trace_steps", []))
            total_ms = (time.perf_counter() - run_start) * 1000.0
            trace_steps.append(
                TraceStep(
                    step=len(trace_steps) + 1,
                    event_type="final_response",
                    tool_name=None,
                    arguments=None,
                    result_summary={"status": status, "tools_called": tools_called},
                    rationale="Returned final grounded response to caller.",
                    duration_ms=round(total_ms, 2),
                )
            )
            self._logger.log_event(
                event="final_response",
                status=status,
                duration_ms=total_ms,
                detail=f"Completed with tools={tools_called}",
            )
            return AgentResponse(
                query=cleaned_query,
                answer=answer,
                tools_called=tools_called,
                trace=trace_steps,
                status=status,
            )
        finally:
            reset_run_id(token)


def create_orchestrator(
    settings: Settings | None = None,
    *,
    logger: StructuredLogger | None = None,
) -> TripMateOrchestrator:
    """Build and initialize all TripMate services, tools, and the LangGraph orchestrator."""
    active_settings = settings or load_settings()
    validate_live_credentials(active_settings)

    active_logger = logger or StructuredLogger(
        level=active_settings.log_level,
        extra_secrets=get_configured_secrets(active_settings),
    )

    embedder = build_embedder(active_settings)
    rag_service = RAGService(
        data_dir=active_settings.data_dir,
        embedder=embedder,
        top_k=active_settings.rag_top_k,
        min_score=active_settings.rag_min_score,
    )
    rag_service.build_index()

    weather_service = WeatherService()
    tools, _ = build_tools(rag_service, weather_service, logger=active_logger)
    chat_model = build_chat_model(active_settings)

    return TripMateOrchestrator(
        settings=active_settings,
        chat_model=chat_model,
        tools=tools,
        logger=active_logger,
    )
