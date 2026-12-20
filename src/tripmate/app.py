"""Minimal, user-friendly Streamlit chat frontend for TripMate."""

from __future__ import annotations

import json

import streamlit as st

from tripmate.agent.orchestrator import TripMateOrchestrator, create_orchestrator
from tripmate.cli import format_trace
from tripmate.config import get_configured_secrets, load_settings
from tripmate.logging_utils import StructuredLogger
from tripmate.models import AgentResponse
from tripmate.services.rag_service import RAGEmbeddingError
from tripmate.services.weather_service import SUPPORTED_CITIES

EXAMPLE_QUERIES: tuple[tuple[str, str], ...] = (
    ("Tokyo Local Customs (RAG)", "What are the local customs I should know before visiting Tokyo?"),
    ("Barcelona Visa Info (RAG)", "Do I need a visa for Barcelona?"),
    ("Reykjavik January Weather", "What is the weather like in Reykjavik in January?"),
    ("Bangkok July Packing (Multi-Tool)", "What should I pack for Bangkok in July?"),
    ("Flight Booking (Out-of-Scope)", "Can you book my flight to Tokyo next Friday?"),
    ("Ambiguous Query (Clarification)", "What should I pack?"),
)


@st.cache_resource(show_spinner="Loading TripMate destination index and agent...")
def _get_cached_orchestrator() -> TripMateOrchestrator:
    """Initialize and cache the TripMate orchestrator once per Streamlit server process."""
    settings = load_settings()
    logger = StructuredLogger(
        level=settings.log_level,
        extra_secrets=get_configured_secrets(settings),
    )
    return create_orchestrator(settings, logger=logger)


def _load_orchestrator() -> tuple[TripMateOrchestrator | None, str | None]:
    """Return the cached orchestrator or a user-friendly startup error message."""
    try:
        return _get_cached_orchestrator(), None
    except (ValueError, FileNotFoundError, RAGEmbeddingError) as exc:
        return None, str(exc)
    except Exception as exc:
        return None, f"Unexpected startup failure ({type(exc).__name__}): {exc}"


def _render_trace(response: AgentResponse) -> None:
    """Render structured tool execution and reasoning trace inside an expander."""
    tools_label = ", ".join(response.tools_called) if response.tools_called else "None"
    with st.expander(f"Reasoning & Tool Trace (status: {response.status} | tools: {tools_label})"):
        st.caption(f"Status: `{response.status}` · Tools called: `{tools_label}`")
        for step in response.trace:
            parts = [f"Step {step.step}", f"**{step.event_type}**"]
            if step.tool_name:
                parts.append(f"`{step.tool_name}`")
            if step.duration_ms is not None:
                parts.append(f"({step.duration_ms:.1f} ms)")
            st.markdown(" ".join(parts))
            if step.rationale:
                st.caption(step.rationale)
            if step.arguments is not None:
                st.code(json.dumps(step.arguments, indent=2, ensure_ascii=False), language="json")
            if step.result_summary is not None:
                if isinstance(step.result_summary, (dict, list)):
                    st.code(
                        json.dumps(step.result_summary, indent=2, ensure_ascii=False),
                        language="json",
                    )
                else:
                    st.text(str(step.result_summary))
        with st.popover("View raw CLI trace"):
            st.code(format_trace(response), language="text")


def _render_assistant_response(response: AgentResponse, *, verbose: bool) -> None:
    """Display the assistant's answer with clear status styling and optional trace."""
    if response.status == "error":
        st.error(response.answer)
    elif response.status == "validation_error":
        st.warning(response.answer)
    else:
        st.markdown(response.answer)

    if verbose and response.trace:
        _render_trace(response)


def _render_sidebar() -> bool:
    """Render sidebar controls, supported cities, and clickable example queries."""
    with st.sidebar:
        st.header("TripMate")
        st.caption(
            "Agentic travel assistant powered by LangGraph, ChromaDB RAG, "
            "and seasonal weather estimates."
        )

        st.subheader("Options")
        verbose = st.toggle(
            "Verbose mode (show tool trace)",
            value=True,
            key="tripmate_verbose",
        )
        if st.button("Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_query = None

        st.divider()
        st.subheader("Supported Cities")
        st.markdown(", ".join(SUPPORTED_CITIES))

        st.divider()
        st.subheader("Example Queries")
        for label, example_query in EXAMPLE_QUERIES:
            if st.button(label, key=f"example::{label}", use_container_width=True):
                st.session_state.pending_query = example_query

        st.divider()
        st.caption(
            "Note: Destination guides are simplified, non-authoritative reference "
            "notes. Weather figures reflect typical seasonal averages."
        )
    return verbose


def main() -> None:
    """Run the TripMate Streamlit application."""
    st.set_page_config(
        page_title="TripMate — Travel Assistant",
        page_icon="🧳",
        layout="centered",
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_query" not in st.session_state:
        st.session_state.pending_query = None

    verbose = _render_sidebar()

    st.title("TripMate Travel Assistant")
    st.caption(
        "Ask about visa & entry notes, best time to visit, local customs, "
        "packing tips, safety & health, or seasonal weather for "
        "Bangkok, Barcelona, Reykjavik, and Tokyo."
    )

    orchestrator, startup_error = _load_orchestrator()
    if startup_error:
        st.error(f"TripMate startup error: {startup_error}")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            stored_response: AgentResponse | None = msg.get("response")
            if msg["role"] == "assistant" and stored_response is not None:
                _render_assistant_response(stored_response, verbose=verbose)
            else:
                st.markdown(msg["content"])

    typed_query = st.chat_input(
        "Ask a travel question (e.g., What should I pack for Bangkok in July?)"
    )
    pending_query = st.session_state.pending_query
    st.session_state.pending_query = None
    active_query = typed_query if typed_query is not None else pending_query

    if active_query is not None:
        st.session_state.messages.append(
            {"role": "user", "content": active_query, "response": None}
        )
        with st.chat_message("user"):
            st.markdown(active_query)

        with st.chat_message("assistant"):
            if orchestrator is None:
                err_text = (
                    "TripMate is unavailable right now due to a startup configuration "
                    f"error: {startup_error}"
                )
                st.error(err_text)
                st.session_state.messages.append(
                    {"role": "assistant", "content": err_text, "response": None}
                )
            else:
                with st.spinner("Reasoning and checking travel tools..."):
                    response = orchestrator.run(active_query)
                _render_assistant_response(response, verbose=verbose)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response.answer,
                        "response": response,
                    }
                )


if __name__ == "__main__":
    main()
